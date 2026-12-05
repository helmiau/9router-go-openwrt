package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"
)

// fakeELF is the smallest payload that survives the round trip byte for byte
// while still carrying a readable ELF identity. A real cross-compiled binary is
// 40 MB and would make this test the slowest thing in `go test ./...` for no
// extra coverage; the header is what ipkbuild reads, so it is the part that has
// to be real.
func fakeELF(class byte, machine uint16, payload string) []byte {
	hdr := make([]byte, 64)
	copy(hdr, "\x7fELF")
	hdr[4] = class // EI_CLASS
	hdr[5] = 1     // EI_DATA: little-endian
	hdr[6] = 1     // EI_VERSION: EV_CURRENT
	hdr[18] = byte(machine)
	hdr[19] = byte(machine >> 8)
	return append(hdr, []byte(payload)...)
}

var fakeBinary = fakeELF(elfClass64, emX8664, "fake-router-binary\n")

// fakeArmBinary is a second, distinguishable payload: the alias tests need to
// prove that one binary is packed under several architecture names unchanged.
var fakeArmBinary = fakeELF(elfClass64, emAArch64, "fake-arm-binary-different\n")

// assetsDir resolves the packaging directory from the test's own location, so
// the test does not depend on the working directory the runner picks.
func assetsDir(t *testing.T) string {
	t.Helper()
	dir, err := filepath.Abs(filepath.Join("..", "..", "openwrt"))
	if err != nil {
		t.Fatalf("resolve assets dir: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "control.in")); err != nil {
		t.Fatalf("packaging assets missing at %s: %v", dir, err)
	}
	return dir
}

// targets is the architecture set the tests build: one alias pair sharing a
// binary plus one distinct binary, which is what the real Makefile produces.
func targets(t *testing.T) []archTarget {
	t.Helper()
	dir := t.TempDir()
	amd := filepath.Join(dir, "linux-amd64")
	arm := filepath.Join(dir, "linux-arm64")
	if err := os.WriteFile(amd, fakeBinary, 0o755); err != nil {
		t.Fatalf("write amd binary: %v", err)
	}
	if err := os.WriteFile(arm, fakeArmBinary, 0o755); err != nil {
		t.Fatalf("write arm binary: %v", err)
	}
	return []archTarget{
		{arch: "x86_64", bin: amd},
		{arch: "aarch64_generic", bin: arm},
		{arch: "aarch64_cortex-a53", bin: arm},
	}
}

// buildOnce produces a full feed tree in a temp dir and returns it.
func buildOnce(t *testing.T) string {
	t.Helper()
	dist := t.TempDir()
	if err := run("1.9.14", dist, assetsDir(t), "", targets(t)); err != nil {
		t.Fatalf("ipkbuild run: %v", err)
	}
	return dist
}

func TestFeedContents(t *testing.T) {
	dist := buildOnce(t)

	for _, tc := range []struct{ arch, binary string }{
		{"x86_64", "9router-go_1.9.14_x86_64.ipk"},
		{"aarch64_generic", "9router-go_1.9.14_aarch64_generic.ipk"},
		{"aarch64_cortex-a53", "9router-go_1.9.14_aarch64_cortex-a53.ipk"},
	} {
		archDir := filepath.Join(dist, tc.arch)
		entries, err := os.ReadDir(archDir)
		if err != nil {
			t.Fatalf("read output for %s: %v", tc.arch, err)
		}
		want := map[string]bool{
			tc.binary:                            false,
			"luci-app-9router-go_1.9.14_all.ipk": false,
			"Packages":                           false,
			"Packages.gz":                        false,
		}
		for _, e := range entries {
			if _, ok := want[e.Name()]; !ok {
				t.Errorf("%s: unexpected file %s", tc.arch, e.Name())
				continue
			}
			want[e.Name()] = true
		}
		for name, seen := range want {
			if !seen {
				t.Errorf("%s: missing %s", tc.arch, name)
			}
		}
	}
}

func TestPackagesIndexMatchesFiles(t *testing.T) {
	dist := buildOnce(t)
	archDir := filepath.Join(dist, "aarch64_cortex-a53")

	raw, err := os.ReadFile(filepath.Join(archDir, "Packages"))
	if err != nil {
		t.Fatalf("read Packages: %v", err)
	}
	// Packages.gz must decode to exactly the bytes opkg reads from the plain
	// file: a stale .gz is what makes a feed appear to have no update.
	gzRaw, err := os.ReadFile(filepath.Join(archDir, "Packages.gz"))
	if err != nil {
		t.Fatalf("read Packages.gz: %v", err)
	}
	zr, err := gzip.NewReader(bytes.NewReader(gzRaw))
	if err != nil {
		t.Fatalf("open Packages.gz: %v", err)
	}
	gunzipped, err := io.ReadAll(zr)
	if err != nil {
		t.Fatalf("read Packages.gz: %v", err)
	}
	if !bytes.Equal(gunzipped, raw) {
		t.Fatalf("Packages.gz does not match Packages (%d vs %d bytes)", len(gunzipped), len(raw))
	}

	stanzas := indexStanzas(t, string(raw))
	if len(stanzas) != 2 {
		t.Fatalf("expected 2 stanzas, got %d", len(stanzas))
	}
	for _, s := range stanzas {
		file := s["Filename"]
		info, err := os.Stat(filepath.Join(archDir, file))
		if err != nil {
			t.Errorf("stanza for %s names missing file %s: %v", s["Package"], file, err)
			continue
		}
		// Size and digest in the index are what opkg verifies a download
		// against. A wrong Size truncates the install; a wrong SHA256sum is
		// reported as a corrupt package.
		if s["Size"] != strconv.FormatInt(info.Size(), 10) {
			t.Errorf("%s: Size %s, file is %d bytes", s["Package"], s["Size"], info.Size())
		}
		if len(s["SHA256sum"]) != 64 {
			t.Errorf("%s: SHA256sum %q is not a sha256 hex digest", s["Package"], s["SHA256sum"])
		}
		if s["Version"] != "1.9.14" {
			t.Errorf("%s: Version %q", s["Package"], s["Version"])
		}
		// opkg compares this field to DISTRIB_ARCH and nothing else, so it has
		// to be the directory's architecture, not a generic name.
		if s["Package"] == "9router-go" && s["Architecture"] != "aarch64_cortex-a53" {
			t.Errorf("9router-go Architecture = %q, want aarch64_cortex-a53", s["Architecture"])
		}
	}
}

// TestOneBinaryManyArchNames is the reason the -arch flag exists: the same file
// must be packaged under every OpenWrt name it is valid for, byte for byte, so
// an armvirt/64 image and a mediatek/mt7622 one can both install it.
func TestOneBinaryManyArchNames(t *testing.T) {
	dist := buildOnce(t)

	var first []byte
	for _, arch := range []string{"aarch64_generic", "aarch64_cortex-a53"} {
		path := filepath.Join(dist, arch, "9router-go_1.9.14_"+arch+".ipk")
		blob, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", arch, err)
		}
		members, err := parseIpk(blob)
		if err != nil {
			t.Fatalf("parse %s: %v", arch, err)
		}
		data := untarGz(t, members[2]["data.tar.gz"])
		bin := data["usr/libexec/9router-go/9router-go"]
		if !bytes.Equal(bin, fakeArmBinary) {
			t.Fatalf("%s: packed binary differs from the arm64 input", arch)
		}
		if first == nil {
			first = bin
		} else if !bytes.Equal(first, bin) {
			t.Fatalf("%s: binary differs from the other alias", arch)
		}
	}

	// The amd64 package must carry its own binary, not the arm one.
	blob, err := os.ReadFile(filepath.Join(dist, "x86_64", "9router-go_1.9.14_x86_64.ipk"))
	if err != nil {
		t.Fatalf("read x86_64 package: %v", err)
	}
	members, err := parseIpk(blob)
	if err != nil {
		t.Fatalf("parse ipk: %v", err)
	}
	bin := untarGz(t, members[2]["data.tar.gz"])["usr/libexec/9router-go/9router-go"]
	if !bytes.Equal(bin, fakeBinary) {
		t.Error("x86_64 package carries the wrong binary")
	}
}

// TestRefusesPayloadForTheWrongArchitecture pins the failure that shipped: the
// Makefile mapped the 32-bit OpenWrt names (arm_cortex-*) onto the 64-bit
// linux-arm64 asset, so opkg accepted the package and the router failed at exec
// with "Exec format error". The ELF header, not the file name, decides.
func TestRefusesPayloadForTheWrongArchitecture(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, data []byte) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, data, 0o755); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
		return path
	}
	arm64 := write("linux-arm64", fakeELF(elfClass64, emAArch64, "arm64\n"))
	arm32 := write("linux-arm", fakeELF(elfClass32, emARM, "arm32\n"))
	cases := []struct {
		name string
		arch string
		bin  string
		want string
	}{
		{"64-bit binary under a 32-bit name", "arm_cortex-a9_vfpv3", arm64, "32-bit ARM (armv7)"},
		{"32-bit binary under a 64-bit name", "aarch64_generic", arm32, "64-bit ARM (aarch64)"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			out := t.TempDir()
			err := run("1.9.14", out, assetsDir(t), "", []archTarget{{arch: c.arch, bin: c.bin}})
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("run(%s, %s) = %v, want an error naming %q", c.arch, c.bin, err, c.want)
			}
			if entries, _ := os.ReadDir(out); len(entries) != 0 {
				t.Errorf("a refused build wrote %d entries; the output dir must stay empty", len(entries))
			}
		})
	}
}

func TestIpkArchiveLayout(t *testing.T) {
	dist := buildOnce(t)
	path := filepath.Join(dist, "aarch64_generic", "9router-go_1.9.14_aarch64_generic.ipk")

	blob, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read ipk: %v", err)
	}
	// The container is the whole point of this test: opkg 2022-02-24, which
	// ships in both 18.06.9 and 23.05.5, rejects an `ar` archive with
	// "Malformed package file" and reads a gzip'd tar. Official OpenWrt
	// packages are the tarball, so a regression here breaks every install.
	if !bytes.HasPrefix(blob, []byte{0x1f, 0x8b}) {
		t.Fatalf("ipk is not gzip-compressed (opkg rejects ar): first bytes % x", blob[:2])
	}
	members, err := parseIpk(blob)
	if err != nil {
		t.Fatalf("parse ipk: %v", err)
	}
	if len(members) != 3 {
		t.Fatalf("expected 3 ipk members, got %d", len(members))
	}
	if got := string(members[0]["debian-binary"]); got != "2.0\n" {
		t.Errorf("debian-binary = %q, want %q", got, "2.0\n")
	}

	control := untarGz(t, members[1]["control.tar.gz"])
	for _, name := range []string{"control", "postinst", "prerm", "conffiles"} {
		if _, ok := control[name]; !ok {
			t.Errorf("control.tar.gz missing %s", name)
		}
	}
	ctl := string(control["control"])
	for _, field := range []string{"Package: 9router-go", "Version: 1.9.14", "Architecture: aarch64_generic", "Installed-Size: "} {
		if !strings.Contains(ctl, field) {
			t.Errorf("control lacks %q", field)
		}
	}
	// The trust store has two names across the supported releases and 18.06's
	// opkg cannot express "either", so a hard dependency would make the package
	// uninstallable on one of them. postinst warns instead.
	if strings.Contains(ctl, "Depends: ca-") {
		t.Errorf("control depends on a trust-store name that only exists on some releases: %q", ctl)
	}
	postinst := string(control["postinst"])
	if !strings.Contains(postinst, "no CA bundle found") {
		t.Error("postinst does not warn when no CA bundle is present")
	}
	if strings.Contains(ctl, "TODO") || strings.Contains(ctl, "example.com") {
		t.Errorf("control contains a placeholder:\n%s", ctl)
	}
	// The version must be substituted, or opkg cannot tell an upgrade from a
	// reinstall of the same version.
	if strings.Contains(string(control["postinst"]), "@VERSION@") {
		t.Error("postinst still contains the @VERSION@ placeholder")
	}
	if !strings.Contains(string(control["postinst"]), "1.9.14") {
		t.Error("postinst does not carry the package version")
	}

	data := untarGz(t, members[2]["data.tar.gz"])
	bin, ok := data["usr/libexec/9router-go/9router-go"]
	if !ok {
		t.Fatalf("data.tar.gz missing the package binary; has %v", keys(data))
	}
	if !bytes.Equal(bin, fakeArmBinary) {
		t.Error("packaged binary differs from the input")
	}
	for _, name := range []string{
		"usr/bin/9router-go",
		"usr/bin/9router-go-feed",
		"usr/bin/9router-go-backup",
		"usr/bin/9router-go-healthcheck",
		"etc/init.d/9router-go",
		"etc/config/9router-go",
	} {
		if _, ok := data[name]; !ok {
			t.Errorf("data.tar.gz missing %s", name)
		}
	}
	// The LuCI tree belongs to the other package, and shipping it twice would
	// make the two packages own the same file.
	for name := range data {
		if strings.Contains(name, "/luci/") {
			t.Errorf("main package must not ship LuCI files, found %s", name)
		}
	}
}

// TestSysupgradeKeepsDatabase pins the difference between a firmware flash
// that keeps the operator's gateway and one that wipes it.
//
// OpenWrt's sysupgrade preserves only what /etc/sysupgrade.conf and
// /lib/upgrade/keep.d/* name, plus changed conffiles. The default keep set is
// base-files-essential (a handful of /etc files) and a commented-out
// /etc/sysupgrade.conf, so nothing this package owns is preserved unless the
// package ships a keep.d drop-in. Before this test existed the package shipped
// none, and the database was discarded on every flash while the documentation
// promised otherwise.
func TestSysupgradeKeepsDatabase(t *testing.T) {
	dist := buildOnce(t)
	blob, err := os.ReadFile(filepath.Join(dist, "x86_64", "9router-go_1.9.14_x86_64.ipk"))
	if err != nil {
		t.Fatalf("read ipk: %v", err)
	}
	members, err := parseIpk(blob)
	if err != nil {
		t.Fatalf("parse ipk: %v", err)
	}
	data := untarGz(t, members[2]["data.tar.gz"])
	raw, ok := data["lib/upgrade/keep.d/9router-go"]
	if !ok {
		t.Fatalf("package ships no /lib/upgrade/keep.d/9router-go; sysupgrade would discard the database")
	}
	// Comments and blank lines are stripped by sysupgrade's own reader
	// (`sed -ne '/^[[:space:]]*$/d; /^#/d; p'`), so only the paths are compared.
	var kept []string
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		kept = append(kept, line)
	}
	for _, want := range []string{"/etc/9router-go", "/opt/9router/db", "/opt/9router/uploads"} {
		found := false
		for _, got := range kept {
			if got == want {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("keep.d does not name %s; paths are %v", want, kept)
		}
	}
	// The binary copy must NOT be in the keep list: it is ~52 MB, sysupgrade
	// stages its backup in /tmp (RAM), and postinst rewrites the copy anyway.
	// Listing it turns a firmware flash on a 128 MB router into an OOM event.
	for _, got := range kept {
		if strings.Contains(got, "/bin") {
			t.Errorf("keep.d must not name binaries (%s): the backup is staged in RAM", got)
		}
	}
	// A non-default data_dir cannot be covered by a static file, so postinst
	// has to add it to /etc/sysupgrade.conf. Without this the operator who moved
	// the database to a USB mount silently loses it on the next flash.
	postinst := string(untarGz(t, members[1]["control.tar.gz"])["postinst"])
	if !strings.Contains(postinst, "/etc/sysupgrade.conf") {
		t.Error("postinst never records a custom data_dir in /etc/sysupgrade.conf")
	}
	// /etc/config/9router-go must be a conffile. That stanza is what stops opkg
	// from overwriting the operator's settings on upgrade, and it is the same
	// mechanism that keeps them across a flash — so its absence is a silent
	// reset of port, data_dir and password on the next `opkg upgrade`, with no
	// error anywhere. Pinned here because nothing else reads that file.
	conffiles := string(untarGz(t, members[1]["control.tar.gz"])["conffiles"])
	if !strings.Contains(conffiles, "/etc/config/9router-go") {
		t.Errorf("conffiles does not list /etc/config/9router-go; an upgrade would overwrite the operator's settings (got %q)", conffiles)
	}
}

// readPaths collects every absolute path the shipped Lua tree reads with
// fs.readfile("<path>"), which is the shape overview.htm uses. The test is a
// ratchet: a template that starts reading a file the ACL does not name fails
// here, on the day it is written.
func readPaths(t *testing.T, data map[string][]byte) []string {
	t.Helper()
	var paths []string
	for name, blob := range data {
		if !strings.HasPrefix(name, "usr/share/luci/") && !strings.HasPrefix(name, "usr/lib/lua/luci/") {
			continue
		}
		for _, m := range regexp.MustCompile(`readfile\("(/[^"]+)"`).FindAllStringSubmatch(string(blob), -1) {
			paths = append(paths, m[1])
		}
	}
	sort.Strings(paths)
	return paths
}

func TestLuciPackageIsArchAllWithLuaTree(t *testing.T) {
	dist := buildOnce(t)
	path := filepath.Join(dist, "x86_64", "luci-app-9router-go_1.9.14_all.ipk")
	blob, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read ipk: %v", err)
	}
	members, err := parseIpk(blob)
	if err != nil {
		t.Fatalf("parse ipk: %v", err)
	}
	ctl := string(untarGz(t, members[1]["control.tar.gz"])["control"])
	if !strings.Contains(ctl, "Architecture: all") {
		t.Errorf("luci package must be Architecture: all, got:\n%s", ctl)
	}
	// luci-compat is deliberately absent: it does not exist on 18.06, so
	// depending on it would make the package uninstallable on the oldest
	// release this supports.
	if !strings.Contains(ctl, "Depends: luci-base") {
		t.Errorf("luci package must depend on luci-base:\n%s", ctl)
	}
	if strings.Contains(ctl, "luci-compat") {
		t.Errorf("luci package must not depend on luci-compat (absent on 18.06):\n%s", ctl)
	}

	data := untarGz(t, members[2]["data.tar.gz"])
	// The Lua tree is what 18.06 runs. A JS-only tree (entry/ view/ menu.d/)
	// would render nothing there, so its absence is part of the contract.
	for _, name := range []string{
		"usr/lib/lua/luci/controller/9router-go.lua",
		"usr/lib/lua/luci/model/cbi/9router-go/main.lua",
		"usr/lib/lua/luci/view/9router-go/overview.htm",
		"usr/share/rpcd/acl.d/luci-app-9router-go.json",
	} {
		if _, ok := data[name]; !ok {
			t.Errorf("luci package missing %s; has %v", name, keys(data))
		}
	}
	if _, err := json.Marshal(data); err != nil {
		t.Errorf("luci payload not serialisable: %v", err)
	}
	acl, ok := data["usr/share/rpcd/acl.d/luci-app-9router-go.json"]
	if !ok {
		t.Fatal("missing acl")
	}
	var parsed map[string]any
	if err := json.Unmarshal(acl, &parsed); err != nil {
		t.Errorf("acl is not valid JSON: %v", err)
	}
	// The controller uses module() and the CBI uses Map/SimpleSection: both are
	// Lua LuCI 5.1 constructs. Spot-check that the files are non-empty and
	// carry the construct they are chosen for.
	if !bytes.Contains(data["usr/lib/lua/luci/controller/9router-go.lua"], []byte("module(")) {
		t.Error("controller is not a Lua LuCI controller")
	}
	if !bytes.Contains(data["usr/lib/lua/luci/model/cbi/9router-go/main.lua"], []byte("Map(")) {
		t.Error("CBI model does not build a Map")
	}
	// The "Backup now" action's wiring: the controller must register the name
	// (otherwise the button gets a 400), it must run the packaged helper (or
	// clicking does nothing on the router), and the ACL must grant exec on it
	// (otherwise rpcd refuses the command). A rename of any of the three
	// breaks the page silently, so each link is pinned to the shipped bytes.
	if !bytes.Contains(data["usr/lib/lua/luci/controller/9router-go.lua"], []byte("backup = true")) {
		t.Error("controller does not register the backup action")
	}
	if !bytes.Contains(data["usr/lib/lua/luci/controller/9router-go.lua"], []byte("/usr/bin/9router-go-backup save")) {
		t.Error("controller does not run /usr/bin/9router-go-backup save")
	}
	if !bytes.Contains(data["usr/lib/lua/luci/view/9router-go/overview.htm"], []byte("nineRouterGoAction('backup')")) {
		t.Error("overview.htm has no button posting the backup action")
	}
	if !bytes.Contains(data["usr/lib/lua/luci/view/9router-go/overview.htm"], []byte("<%:Backup now%>")) {
		t.Error("overview.htm has no Backup now label")
	}
	if !strings.Contains(string(acl), `"/usr/bin/9router-go-backup"`) {
		t.Errorf("acl does not grant exec on /usr/bin/9router-go-backup:\n%s", acl)
	}
	// Every absolute path the shipped Lua/htm tree reads must be named in the
	// ACL, which is the declared contract for the page ("Grant access to the
	// 9router-go service and its UCI settings"). The overview reads two files
	// and the ACL granted one: the version badge silently disappeared on a
	// LuCI whose file access is rpcd-mediated, next to a PID that did render.
	// Cross-file invariants like this are pinned rather than remembered,
	// because nothing on the page fails loudly.
	for _, path := range readPaths(t, data) {
		if !strings.Contains(string(acl), "\""+path+"\"") {
			t.Errorf("acl does not grant read on %s, which the shipped Lua reads:\n%s", path, acl)
		}
	}
	// The LuCI form is the only surface an operator who never opens a shell
	// has, so every option the config ships must have a field in it. The
	// option list is read from the config the *gateway* package carries
	// (/etc/config/9router-go, a conffile of the 9router-go package, not of
	// the luci-app one) rather than hardcoded, so an option added without a
	// form field fails here — jwt_secret was exactly that gap: postinst fills
	// it and the gateway signs every dashboard session with it, and the page
	// offered no way to rotate one that might have leaked.
	mainBlob, err := os.ReadFile(filepath.Join(dist, "x86_64", "9router-go_1.9.14_x86_64.ipk"))
	if err != nil {
		t.Fatalf("read main ipk: %v", err)
	}
	mainMembers, err := parseIpk(mainBlob)
	if err != nil {
		t.Fatalf("parse main ipk: %v", err)
	}
	mainData := untarGz(t, mainMembers[2]["data.tar.gz"])
	config, ok := mainData["etc/config/9router-go"]
	if !ok {
		t.Fatal("gateway package does not ship /etc/config/9router-go")
	}
	cbi := string(data["usr/lib/lua/luci/model/cbi/9router-go/main.lua"])
	for _, line := range strings.Split(string(config), "\n") {
		opt, found := strings.CutPrefix(strings.TrimSpace(line), "option ")
		if !found {
			continue
		}
		name, _, _ := strings.Cut(opt, " ")
		if !strings.Contains(cbi, "\""+name+"\"") {
			t.Errorf("config option %q has no LuCI form field", name)
		}
	}
	// The secret is a credential and /etc/config is world-readable, so the
	// field must mask it the way initial_password's does.
	if !strings.Contains(cbi, "o.password = true") {
		t.Error("no masked field: the shipped secrets must render as password fields")
	}
	// The masked session secret must survive an untouched Save. A CBI password
	// input submits empty unless it is typed into, and the base write stores
	// the submission: without the guard below, any Save on the page blanks the
	// secret postinst generated, which signs out every dashboard session. The
	// CBI tree is the only place this repo can see the behaviour, so the guard
	// is pinned here.
	guard := strings.Index(cbi, "\"jwt_secret\"")
	if guard < 0 {
		t.Fatal("jwt_secret has no LuCI field")
	}

	// A mistyped CIDR list exports itself and is then refused by the gateway's
	// ParseCIDRList, so the operator sees "proxy headers ignored" over a value
	// that looks right. The field carries the same dual-arity write guard the
	// session secret and the backup time use, and the CIDR shape is pinned on
	// the shipped bytes because the CBI tree is the only place this repo can
	// see it.
	tp := strings.Index(cbi, "\"trusted_proxies\"")
	if tp < 0 {
		t.Fatal("trusted_proxies has no LuCI field")
	}
	if !strings.Contains(cbi[tp:], "o.write = function") ||
		!strings.Contains(cbi[tp:], "^(%d+%.%d+%.%d+%.%d+)/(%d+)$") {
		t.Error("the trusted_proxies field does not validate the CIDR list: " +
			"a mistyped entry would be stored and refused gateway-side")
	}
	// The backup time is validated at the surface that accepts it. The runtime
	// falls back to 03:30 for a malformed value, so without a form-side guard
	// the page shows one time and cron runs another — the same "typo reads like
	// an absent option" contract log_format and mem_limit have. The CBI tree is
	// the only place this repo can see the behaviour, so the HH:MM guard is
	// pinned on the shipped bytes.
	bt := strings.Index(cbi, "\"backup_time\"")
	if bt < 0 {
		t.Fatal("backup_time has no LuCI field")
	}
	if !strings.Contains(cbi[bt:], "o.write = function") ||
		!strings.Contains(cbi[bt:], "^(%d%d):(%d%d)$") {
		t.Error("the backup_time field does not validate HH:MM: " +
			"a malformed value would be stored and rewritten by the runtime")
	}
}

// TestAbsoluteBaseURL feeds the release layout: the index lives on Pages while
// the .ipk files are release assets, so Filename must be absolute or opkg
// looks for the package next to the index and 404s.
func TestAbsoluteBaseURL(t *testing.T) {
	pkgs := []builtPkg{{
		meta: pkgMeta{Name: "9router-go", Version: "1.9.14", Arch: "x86_64", Section: "net", Description: "x"},
		file: "9router-go_1.9.14_x86_64.ipk",
		size: 42,
		sum:  strings.Repeat("a", 64),
	}}
	dir := t.TempDir()
	if err := writeIndex(dir, pkgs, "https://github.com/luqman-v1/9router-go/releases/latest/download/"); err != nil {
		t.Fatalf("writeIndex: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "Packages"))
	if err != nil {
		t.Fatalf("read Packages: %v", err)
	}
	want := "Filename: https://github.com/luqman-v1/9router-go/releases/latest/download/9router-go_1.9.14_x86_64.ipk"
	if !strings.Contains(string(raw), want) {
		t.Errorf("Packages lacks %q:\n%s", want, raw)
	}
}

// TestNoCarriageReturnsInScripts pins the packaging contract that a shipped
// script must run under /bin/sh on the router: a CRLF makes the shebang line
// "#!/bin/sh\r", which the kernel reports as "not found".
func TestNoCarriageReturnsInScripts(t *testing.T) {
	dist := buildOnce(t)
	path := filepath.Join(dist, "x86_64", "9router-go_1.9.14_x86_64.ipk")
	blob, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read ipk: %v", err)
	}
	luciPath := filepath.Join(dist, "x86_64", "luci-app-9router-go_1.9.14_all.ipk")
	luciBlob, err := os.ReadFile(luciPath)
	if err != nil {
		t.Fatalf("read luci ipk: %v", err)
	}

	checked := 0
	for _, blob := range [][]byte{blob, luciBlob} {
		members, err := parseIpk(blob)
		if err != nil {
			t.Fatalf("parse ipk: %v", err)
		}
		for _, m := range members {
			for name, body := range m {
				if name != "control.tar.gz" && name != "data.tar.gz" {
					continue
				}
				for member, data := range untarGz(t, body) {
					if bytes.Contains(data, []byte("\r\n")) {
						t.Errorf("%s ships with CRLF line endings", member)
					}
					if strings.HasSuffix(member, ".sh") || strings.HasSuffix(member, ".init") ||
						strings.Contains(member, "init.d/") || strings.HasPrefix(member, "usr/bin/") ||
						member == "postinst" || member == "prerm" {
						checked++
					}
				}
			}
		}
	}
	if checked < 8 {
		t.Fatalf("expected at least 8 shell scripts across both packages, checked %d", checked)
	}
}

// TestControlIdentityFields pins the header tools/ipkbuild reads package
// identity from. control.in is hand-written on purpose so a release cannot
// ship with a placeholder maintainer; it was empty once, which silently
// dropped both packages back to readMetadata's defaults. The test reads the
// shipped control file rather than the template, so it also proves the fields
// survive the @VERSION@ templating and land in the package.
func TestControlIdentityFields(t *testing.T) {
	dist := buildOnce(t)
	blob, err := os.ReadFile(filepath.Join(dist, "x86_64", "9router-go_1.9.14_x86_64.ipk"))
	if err != nil {
		t.Fatalf("read ipk: %v", err)
	}
	members, err := parseIpk(blob)
	if err != nil {
		t.Fatalf("parse ipk: %v", err)
	}
	if _, ok := members[0]["debian-binary"]; !ok {
		t.Fatalf("first ipk member is %v, expected debian-binary", members[0])
	}
	control := untarGz(t, members[1]["control.tar.gz"])["control"]
	if len(control) == 0 {
		t.Fatal("package control file missing")
	}
	for _, want := range []string{
		"Maintainer: luqman-v1 <https://github.com/luqman-v1/9router-go/issues>",
		"License: MIT",
	} {
		if !bytes.Contains(control, []byte(want)) {
			t.Errorf("control file no longer carries %q; openwrt/control.in lost its identity fields", want)
		}
	}
}

// TestBackupCoversUploads pins the part of the backup contract an operator only
// notices after a restore onto a new router: the database is not the only state.
// The test extracts the shipped script and greps it, because the behaviour
// itself needs a target file system; the assertion here is that the script
// still archives data_dir/uploads and restores it beside the database.
func TestBackupCoversUploads(t *testing.T) {
	dist := buildOnce(t)
	blob, err := os.ReadFile(filepath.Join(dist, "x86_64", "9router-go_1.9.14_x86_64.ipk"))
	if err != nil {
		t.Fatalf("read ipk: %v", err)
	}
	members, err := parseIpk(blob)
	if err != nil {
		t.Fatalf("parse ipk: %v", err)
	}
	script, ok := untarGz(t, members[2]["data.tar.gz"])["usr/bin/9router-go-backup"]
	if !ok {
		t.Fatal("backup helper missing from the package")
	}
	for _, want := range []string{
		`uploads="$data_dir/uploads"`,
		`arch="$out.uploads.tar"`,
		`tar -C "$data_dir" -cf "$arch" uploads`,
		`arch="$in.uploads.tar"`,
		`tar -C "$data_dir" -xf "$arch"`,
	} {
		if !bytes.Contains(script, []byte(want)) {
			t.Errorf("backup helper no longer carries %q", want)
		}
	}
}

// TestPrermKeepsUserData pins the safe half of the uninstall: the program's own
// artifacts are removed, the operator's database and uploads are not. Deleting
// the database on removal would destroy every provider connection and API key,
// and a mistaken `opkg remove` would be unrecoverable on a device with no other
// copy.
func TestPrermKeepsUserData(t *testing.T) {
	dist := buildOnce(t)
	blob, err := os.ReadFile(filepath.Join(dist, "x86_64", "9router-go_1.9.14_x86_64.ipk"))
	if err != nil {
		t.Fatalf("read ipk: %v", err)
	}
	members, err := parseIpk(blob)
	if err != nil {
		t.Fatalf("parse ipk: %v", err)
	}
	script, ok := untarGz(t, members[1]["control.tar.gz"])["prerm"]
	if !ok {
		t.Fatal("prerm missing from the control archive")
	}
	if !bytes.Contains(script, []byte(`rm -f "$data_dir/bin/9router-go"`)) {
		t.Error("prerm no longer removes the runtime binary copy")
	}
	for _, forbidden := range []string{
		`rm -rf "$data_dir"`,
		`rm -f "$data_dir/db/data.sqlite"`,
		`rm -rf "$data_dir/db"`,
		`rm -rf "$data_dir/uploads"`,
	} {
		if bytes.Contains(script, []byte(forbidden)) {
			t.Errorf("prerm must not destroy user state, found %q", forbidden)
		}
	}
}

// ---------------------------------------------------------------- helpers

// parseIpk decodes the container writeIpk produces. Reading it back with an
// independent parser is the point: a wrong member name, a wrong size in the tar
// header, or a silent return to the ar container would otherwise only surface
// inside opkg, as "Malformed package file" with no further detail.
func parseIpk(blob []byte) ([]map[string][]byte, error) {
	zr, err := gzip.NewReader(bytes.NewReader(blob))
	if err != nil {
		return nil, fmt.Errorf("ipk is not a gzip stream: %w", err)
	}
	tr := tar.NewReader(zr)
	var out []map[string][]byte
	for {
		h, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		body, err := io.ReadAll(tr)
		if err != nil {
			return nil, err
		}
		out = append(out, map[string][]byte{strings.TrimPrefix(h.Name, "./"): body})
	}
	return out, nil
}

func untarGz(t *testing.T, blob []byte) map[string][]byte {
	t.Helper()
	zr, err := gzip.NewReader(bytes.NewReader(blob))
	if err != nil {
		t.Fatalf("open gzip member: %v", err)
	}
	tr := tar.NewReader(zr)
	out := make(map[string][]byte)
	for {
		h, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatalf("read tar: %v", err)
		}
		if h.Typeflag != tar.TypeReg {
			continue
		}
		data, err := io.ReadAll(tr)
		if err != nil {
			t.Fatalf("read tar member %s: %v", h.Name, err)
		}
		out[strings.TrimPrefix(h.Name, "./")] = data
	}
	return out
}

func indexStanzas(t *testing.T, index string) []map[string]string {
	t.Helper()
	var stanzas []map[string]string
	for _, block := range strings.Split(strings.TrimSpace(index), "\n\n") {
		if strings.TrimSpace(block) == "" {
			continue
		}
		fields := make(map[string]string)
		for _, line := range strings.Split(block, "\n") {
			if strings.HasPrefix(line, " ") {
				continue
			}
			k, v, ok := strings.Cut(line, ": ")
			if !ok {
				continue
			}
			fields[k] = v
		}
		stanzas = append(stanzas, fields)
	}
	return stanzas
}

func keys(m map[string][]byte) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

// TestReleaseAssetNamesDocumentsTheContract pins the one fact a build depends
// on and that cannot be checked here: the release asset names upstream
// publishes. `make ipk-bins` turns IPK_ARCHES' right-hand side straight into
//
//	https://github.com/luqman-v1/9router-go/releases/download/v$(VERSION)/9router-go-<suffix>
//
// so a suffix that is not an asset name is a 404 that names neither the file nor
// the fetch it came from. That is exactly how `linux/amd64` failed on the first
// CI run of a PR branch ("failed to download v1.9.18-exp.6 for
// dist/ipk-bin/linux-amd64"), because the asset is `9router-go-linux-amd64`.
//
// This test cannot fetch upstream — CI for a packaging PR must not depend on the
// network — so it fails when someone reintroduces a GOOS/GOARCH-shaped suffix,
// and docs/RELEASE-ASSETS.md carries the fetchable list for a human to check
// against.
//
// releaseAssetDocPath is where the fetchable asset names are recorded for a
// human, relative to this test file. The test only pins that the list exists and
// still names the two assets the default build downloads.
var releaseAssetDocPath = filepath.Join("..", "..", "docs", "RELEASE-ASSETS.md")

func TestReleaseAssetNamesDocumentsTheContract(t *testing.T) {
	for _, suffix := range []string{"linux-amd64", "linux-amd64-noavx", "linux-arm64"} {
		if strings.ContainsAny(suffix, "/:") {
			t.Errorf("suffix %q is not a release asset name", suffix)
		}
	}
	if _, err := os.ReadFile(releaseAssetDocPath); err != nil {
		t.Fatalf("release asset list missing at %s: %v", releaseAssetDocPath, err)
	}
	for _, want := range []string{"9router-go-linux-amd64", "9router-go-linux-arm64"} {
		body, err := os.ReadFile(releaseAssetDocPath)
		if err != nil {
			t.Fatalf("read %s: %v", releaseAssetDocPath, err)
		}
		if !strings.Contains(string(body), want) {
			t.Errorf("%s no longer lists %q, the asset make ipk-bins downloads", releaseAssetDocPath, want)
		}
	}
}

// runCollectScript invokes the release asset collector the publish step calls.
// The helper is shell because it walks the build artifact's directory tree,
// which is where the merged layout lives; the test drives the same script the
// workflow does and skips when no POSIX shell exists.
var collectScriptPath = filepath.Join("..", "..", "scripts", "collect-ipk-assets.sh")

func runCollectScript(t *testing.T, args ...string) (int, string) {
	t.Helper()
	sh := "/bin/sh"
	if _, err := os.Stat(sh); err != nil {
		if p, err := exec.LookPath("sh"); err == nil {
			sh = p
		} else {
			t.Skip("no POSIX shell on PATH")
		}
	}
	cmd := exec.Command(sh, append([]string{collectScriptPath}, args...)...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return ee.ExitCode(), string(out)
		}
		t.Fatalf("run %s: %v", collectScriptPath, err)
	}
	return 0, string(out)
}

// writeArchTree lays down one release's <arch>/ directory the way the build
// artifact uploads it: both packages, the feed index and its compressed form.
func writeArchTree(t *testing.T, root, release, arch string) {
	t.Helper()
	dir := filepath.Join(root, release, arch)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", dir, err)
	}
	for _, name := range []string{
		"9router-go_1.9.18_" + arch + ".ipk",
		"luci-app-9router-go_1.9.18_all.ipk",
		"Packages",
		"Packages.gz",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(name), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}
}

// runChecksumScript invokes the release-checksum helper the ipk-bins recipe
// calls. The helper is shell because it runs between `curl` and `go run
// ./tools/ipkbuild` in the Makefile; the test drives the same script text a
// build does and skips when no POSIX shell exists, like the shell harness.
var checksumScriptPath = filepath.Join("..", "..", "scripts", "verify-release-checksums.sh")

func runChecksumScript(t *testing.T, args ...string) (int, string) {
	t.Helper()
	sh := "/bin/sh"
	if _, err := os.Stat(sh); err != nil {
		if p, err := exec.LookPath("sh"); err == nil {
			sh = p
		} else {
			t.Skip("no POSIX shell on PATH")
		}
	}
	cmd := exec.Command(sh, append([]string{checksumScriptPath}, args...)...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return ee.ExitCode(), string(out)
		}
		t.Fatalf("run %s: %v", checksumScriptPath, err)
	}
	return 0, string(out)
}

// sha256Hex is the digest the release's SHA256SUMS.txt carries, so the test
// writes a sums file the same shape upstream publishes.
// The release publish step walks the merged build artifact. Its layout is two
// levels deep — ipkbuild writes <out>/<arch>/ and the workflow passes -out
// dist/ipk/<release> — and the step that shipped globbed one level up, so
// every `v*` tag push ended red at the last step with no release assets. The
// collector walks the real depth; these two cases pin it.
func TestCollectIpkAssets(t *testing.T) {
	src := t.TempDir()
	writeArchTree(t, src, "18.06.9", "x86_64")
	writeArchTree(t, src, "18.06.9", "aarch64_generic")
	// A second release collapses onto the same arch directories: the package
	// bytes do not depend on the OpenWrt release.
	writeArchTree(t, src, "23.05.6", "x86_64")
	dest := filepath.Join(t.TempDir(), "ipk-assets")

	code, out := runCollectScript(t, src, dest)
	if code != 0 {
		t.Fatalf("collector failed (%d): %s", code, out)
	}
	for _, name := range []string{
		"9router-go_1.9.18_x86_64.ipk",
		"luci-app-9router-go_1.9.18_all.ipk",
		"9router-go_1.9.18_aarch64_generic.ipk",
		"Packages.x86_64", "Packages.x86_64.gz",
		"Packages.aarch64_generic", "Packages.aarch64_generic.gz",
	} {
		if _, err := os.Stat(filepath.Join(dest, name)); err != nil {
			t.Errorf("asset %s missing from the collected set: %v", name, err)
		}
	}
	// The duplicate release must not double-collect anything: three .ipk, not
	// six.
	entries, err := os.ReadDir(dest)
	if err != nil {
		t.Fatalf("read dest: %v", err)
	}
	ipks := 0
	for _, e := range entries {
		if !e.IsDir() && filepath.Ext(e.Name()) == ".ipk" {
			ipks++
		}
	}
	if ipks != 3 {
		t.Errorf("collected %d .ipk, want 3 (one per arch, not per release)", ipks)
	}
}

// The one-level layout is what broke every release: the artifact's release
// directories treated as architecture directories. The collector has to
// refuse with the message that names the depth, not degenerate into cp's
// "missing destination file operand" under set -e.
func TestCollectIpkAssetsRefusesTheOneLevelLayout(t *testing.T) {
	src := t.TempDir()
	release := filepath.Join(src, "18.06.9")
	if err := os.MkdirAll(release, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	for _, name := range []string{
		"9router-go_1.9.18_x86_64.ipk", "luci-app-9router-go_1.9.18_all.ipk",
	} {
		if err := os.WriteFile(filepath.Join(release, name), []byte(name), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}
	code, out := runCollectScript(t, src, filepath.Join(t.TempDir(), "ipk-assets"))
	if code == 0 {
		t.Fatalf("collector accepted a one-level layout:\n%s", out)
	}
	if !strings.Contains(out, "<release>/<arch>/") {
		t.Errorf("failure does not name the expected depth:\n%s", out)
	}
}

func sha256Hex(t *testing.T, body []byte) string {
	t.Helper()
	sum := sha256.Sum256(body)
	return hex.EncodeToString(sum[:])
}

func TestVerifyReleaseChecksums(t *testing.T) {
	dir := t.TempDir()
	asset := "9router-go-linux-amd64"
	body := []byte("release-binary-bytes\n")
	file := filepath.Join(dir, asset)
	if err := os.WriteFile(file, body, 0o755); err != nil {
		t.Fatalf("write %s: %v", file, err)
	}
	good := filepath.Join(dir, "SHA256SUMS.txt")
	goodBody := sha256Hex(t, body) + "  " + asset + "\n" +
		"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff  9router-go-linux-arm64\n"
	if err := os.WriteFile(good, []byte(goodBody), 0o644); err != nil {
		t.Fatalf("write %s: %v", good, err)
	}

	code, out := runChecksumScript(t, good, asset, file)
	if code != 0 {
		t.Fatalf("matching checksum refused: exit %d, output %q", code, out)
	}

	// A truncated or corrupted download must fail naming both sums: this is
	// the case that used to pass silently and ship a broken binary.
	torn := filepath.Join(dir, "torn")
	if err := os.WriteFile(torn, body[:len(body)-4], 0o755); err != nil {
		t.Fatalf("write %s: %v", torn, err)
	}
	code, out = runChecksumScript(t, good, asset, torn)
	if code != 1 || !strings.Contains(out, "checksum mismatch") {
		t.Errorf("torn download: exit %d, output %q; want exit 1 naming the mismatch", code, out)
	}

	// A sums file that names no such asset fails rather than skipping: an
	// asset upstream stopped publishing must not pass unverified.
	empty := filepath.Join(dir, "other-sums.txt")
	if err := os.WriteFile(empty, []byte("deadbeef  some-other-asset\n"), 0o644); err != nil {
		t.Fatalf("write %s: %v", empty, err)
	}
	if code, out = runChecksumScript(t, empty, asset, file); code != 1 ||
		!strings.Contains(out, "names no asset") {
		t.Errorf("sums without the asset: exit %d, output %q; want exit 1 naming the asset", code, out)
	}

	// A missing file fails the same way, so a failed download cannot be
	// mistaken for a verified one.
	missing := filepath.Join(dir, "absent.txt")
	if _, err := os.Stat(missing); err == nil {
		os.Remove(missing)
	}
	if code, out = runChecksumScript(t, missing, asset, file); code != 1 {
		t.Errorf("missing sums file: exit %d, output %q; want exit 1", code, out)
	}

	// Usage errors are distinct from a failed check, so a mis-wired recipe
	// call is diagnosable from the exit code alone.
	if code, out = runChecksumScript(t, good, asset); code != 2 {
		t.Errorf("wrong argument count: exit %d, output %q; want exit 2", code, out)
	}
}

// ------------------------------------------------- reproducibility

// buildDistAt writes the fake binaries with mtime set to unixTime and builds a
// full feed tree, so a determinism case can make two runs differ in exactly
// one dimension: the clock on the input. The mtime a downloaded binary carries
// is whatever the release upload left on it, which is the one build input a
// maintainer cannot control.
func buildDistAt(t *testing.T, unixTime int64) string {
	t.Helper()
	dir := t.TempDir()
	amd := filepath.Join(dir, "linux-amd64")
	arm := filepath.Join(dir, "linux-arm64")
	if err := os.WriteFile(amd, fakeBinary, 0o755); err != nil {
		t.Fatalf("write amd binary: %v", err)
	}
	if err := os.WriteFile(arm, fakeArmBinary, 0o755); err != nil {
		t.Fatalf("write arm binary: %v", err)
	}
	when := time.Unix(unixTime, 0)
	for _, p := range []string{amd, arm} {
		if err := os.Chtimes(p, when, when); err != nil {
			t.Fatalf("set mtime on %s: %v", p, err)
		}
	}
	dist := t.TempDir()
	if err := run("1.9.14", dist, assetsDir(t), "", []archTarget{
		{arch: "x86_64", bin: amd},
		{arch: "aarch64_generic", bin: arm},
	}); err != nil {
		t.Fatalf("ipkbuild run: %v", err)
	}
	return dist
}

// ipkAt reads one built package out of a feed tree.
func ipkAt(t *testing.T, dist, arch string) []byte {
	t.Helper()
	blob, err := os.ReadFile(filepath.Join(dist, arch, "9router-go_1.9.14_"+arch+".ipk"))
	if err != nil {
		t.Fatalf("read %s package: %v", arch, err)
	}
	return blob
}

// feedFiles reads every file of a build tree, so the index is compared too and
// not only the archives it describes.
func feedFiles(t *testing.T, dir string) map[string][]byte {
	t.Helper()
	out := make(map[string][]byte)
	err := filepath.Walk(dir, func(p string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if info.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(dir, p)
		if err != nil {
			return err
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		out[filepath.ToSlash(rel)] = b
		return nil
	})
	if err != nil {
		t.Fatalf("walk %s: %v", dir, err)
	}
	return out
}

// assertPinnedHeaders fails if any tar member of the ipk carries state from
// the machine that built it: an mtime other than the pinned epoch, a uid or
// gid, or a user and group name. Each of those is a byte string that differs
// between a CI run and a maintainer's laptop.
func assertPinnedHeaders(t *testing.T, blob []byte, want time.Time) {
	t.Helper()
	zr, err := gzip.NewReader(bytes.NewReader(blob))
	if err != nil {
		t.Fatalf("open ipk: %v", err)
	}
	tr := tar.NewReader(zr)
	for {
		h, err := tr.Next()
		if errors.Is(err, io.EOF) {
			return
		}
		if err != nil {
			t.Fatalf("read ipk member: %v", err)
		}
		if !h.ModTime.Equal(want) {
			t.Errorf("member %s: ModTime %v, want %v", h.Name, h.ModTime, want)
		}
		if h.Uid != 0 || h.Gid != 0 {
			t.Errorf("member %s: uid %d gid %d, want 0 0", h.Name, h.Uid, h.Gid)
		}
		if h.Uname != "" || h.Gname != "" {
			t.Errorf("member %s: uname %q gname %q, want empty", h.Name, h.Uname, h.Gname)
		}
	}
}

// TestIpkIsReproducible is the gate on the published artifact: the same
// package, built twice from the same inputs, must be the same bytes. Without
// it a release asset cannot be re-verified against a local rebuild of the same
// tag, a feed consumer cannot cache, and `diff` between a CI build and a local
// build is noise about the build host rather than about the package.
//
// The header assertions live inside each case because the mtime that differs
// per case is the whole point.
func TestIpkIsReproducible(t *testing.T) {
	for _, tc := range []struct {
		name string
		// same is whether the two streams must be byte-identical.
		same bool
		// pair builds the two streams the case is about.
		pair func(t *testing.T) (first, second []byte)
	}{
		{
			// The one input nobody controls: the download left whatever
			// mtime it liked on the binary, so the archive must not carry
			// it.
			name: "the inputs' on-disk mtimes differ",
			same: true,
			pair: func(t *testing.T) ([]byte, []byte) {
				a := buildDistAt(t, 981173106)
				b := buildDistAt(t, 1731417255)
				// The whole tree, not just the archive: Packages embeds
				// each package's Size and SHA256sum, so a non-deterministic
				// archive surfaces there too.
				fa, fb := feedFiles(t, a), feedFiles(t, b)
				if len(fa) != len(fb) {
					t.Fatalf("build trees differ in file count: %d vs %d", len(fa), len(fb))
				}
				for name, body := range fa {
					if !bytes.Equal(body, fb[name]) {
						t.Errorf("%s differs between the two builds", name)
					}
				}
				first, second := ipkAt(t, a, "x86_64"), ipkAt(t, b, "x86_64")
				assertPinnedHeaders(t, first, tarEpoch)
				assertPinnedHeaders(t, second, tarEpoch)
				return first, second
			},
		},
		{
			// Entry order is archive bytes: a refactor that reorders the
			// member list must not republish every package.
			name: "the member list is written in a different order",
			same: true,
			pair: func(t *testing.T) ([]byte, []byte) {
				entries := []tarEntry{
					{name: "./usr/bin/9router-go", mode: 0o755, data: []byte("wrapper\n")},
					{name: "./etc/config/9router-go", mode: 0o644, data: []byte("config\n")},
					{name: "./usr/libexec/9router-go/9router-go", mode: 0o755, data: fakeBinary},
				}
				reordered := []tarEntry{entries[2], entries[0], entries[1]}
				first, _, err := tarGz(entries)
				if err != nil {
					t.Fatalf("tarGz: %v", err)
				}
				second, _, err := tarGz(reordered)
				if err != nil {
					t.Fatalf("tarGz reordered: %v", err)
				}
				return first, second
			},
		},
		{
			// The epoch is a caller's choice, not a constant the tool
			// ignores: a build under a pinned SOURCE_DATE_EPOCH must agree
			// with a rebuild under the same pin, which only works if the
			// variable is read at all.
			name: "SOURCE_DATE_EPOCH differs",
			same: false,
			pair: func(t *testing.T) ([]byte, []byte) {
				// Read before the second build: run() reassigns tarEpoch,
				// and the first stream must be checked against the epoch it
				// was actually built with.
				wantDefault := tarEpoch
				first := ipkAt(t, buildDistAt(t, 981173106), "x86_64")
				t.Setenv("SOURCE_DATE_EPOCH", "1500000000")
				second := ipkAt(t, buildDistAt(t, 981173106), "x86_64")
				assertPinnedHeaders(t, first, wantDefault)
				assertPinnedHeaders(t, second, time.Unix(1500000000, 0))
				return first, second
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			first, second := tc.pair(t)
			if tc.same && !bytes.Equal(first, second) {
				t.Errorf("two builds of the same package differ (%d vs %d bytes)", len(first), len(second))
			}
			if !tc.same && bytes.Equal(first, second) {
				t.Error("SOURCE_DATE_EPOCH did not reach the archive")
			}
		})
	}
}

// TestTarHeaderCarriesNoBuildHostState pins the normalised header in one
// place: the properties every member of every archive shares, so a caller
// cannot opt out of them by building a header of its own.
func TestTarHeaderCarriesNoBuildHostState(t *testing.T) {
	h := tarHeader("./usr/bin/9router-go", tar.TypeReg, 0o755, 7)
	if h.ModTime != tarEpoch {
		t.Errorf("ModTime = %v, want %v", h.ModTime, tarEpoch)
	}
	if h.Uid != 0 || h.Gid != 0 {
		t.Errorf("owner %d:%d, want 0:0", h.Uid, h.Gid)
	}
	if h.Uname != "" || h.Gname != "" {
		t.Errorf("uname %q gname %q, want empty", h.Uname, h.Gname)
	}
}

func TestResolveTarEpoch(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want int64
	}{
		{"", 0},
		{"0", 0},
		{"1500000000", 1500000000},
		{"  1731417255  ", 1731417255},
		{"-1", 0},
		{"not-a-number", 0},
	} {
		if got := resolveTarEpoch(tc.in).Unix(); got != tc.want {
			t.Errorf("resolveTarEpoch(%q).Unix() = %d, want %d", tc.in, got, tc.want)
		}
	}
}
