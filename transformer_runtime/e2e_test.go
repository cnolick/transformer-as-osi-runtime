package main

import (
	"bytes"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

// TestEndToEnd builds the runtime binary, writes a synthetic model into a
// bundle, and exercises the full create→start→tcp→kill→delete lifecycle.
//
// Skipped on non-Unix (we rely on syscall.Mkfifo / SIGTERM).
func TestEndToEnd(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("posix only")
	}

	dir := t.TempDir()
	binPath := filepath.Join(dir, "transformer-runtime")
	build := exec.Command("go", "build", "-o", binPath, ".")
	build.Stderr = os.Stderr
	if err := build.Run(); err != nil {
		t.Fatalf("build: %v", err)
	}

	bundle := filepath.Join(dir, "bundle")
	rootfs := filepath.Join(bundle, "rootfs")
	if err := os.MkdirAll(rootfs, 0755); err != nil {
		t.Fatal(err)
	}
	synthSafetensors(t, filepath.Join(rootfs, "model.safetensors"))

	// Pick a free port so parallel test runs don't collide.
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := l.Addr().(*net.TCPAddr).Port
	l.Close()

	cfg := fmt.Sprintf(`{
  "ociVersion": "1.0.2",
  "process": { "env": ["TRANSFORMER_ADDR=127.0.0.1:%d"] },
  "root": { "path": "rootfs" }
}`, port)
	if err := os.WriteFile(filepath.Join(bundle, "config.json"), []byte(cfg), 0644); err != nil {
		t.Fatal(err)
	}

	stateRoot := filepath.Join(dir, "state")
	cid := "e2e"
	run := func(args ...string) []byte {
		t.Helper()
		cmd := exec.Command(binPath, append([]string{"--root", stateRoot}, args...)...)
		cmd.Stderr = os.Stderr
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("%v: %v", args, err)
		}
		return out
	}

	run("create", "--bundle", bundle, cid)
	defer run("delete", cid)

	state := run("state", cid)
	if !bytes.Contains(state, []byte(`"status": "created"`)) {
		t.Fatalf("state after create: %s", state)
	}

	run("start", cid)

	// wait for the socket
	var conn net.Conn
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		conn, err = net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", port))
		if err == nil {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if err != nil {
		t.Fatalf("dial: %v", err)
	}

	req := []byte("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
	if _, err := conn.Write(req); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 256)
	conn.SetReadDeadline(time.Now().Add(2 * time.Second))
	n, _ := conn.Read(buf)
	conn.Close()
	if n == 0 {
		t.Fatal("got empty response")
	}
	t.Logf("response (%d bytes): %q", n, buf[:n])

	state = run("state", cid)
	if !bytes.Contains(state, []byte(`"status": "running"`)) {
		t.Fatalf("state after start: %s", state)
	}

	run("kill", cid, "TERM")
	// give serve a moment to actually exit
	time.Sleep(100 * time.Millisecond)
}
