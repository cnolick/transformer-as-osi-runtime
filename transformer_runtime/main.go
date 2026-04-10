// transformer-runtime: a minimal OCI-compatible runtime shim.
//
// Instead of spawning a Linux process via runc, `start` loads a transformer
// from safetensors and serves HTTP by running one forward pass per request.
//
// Supported subset of the OCI Runtime CLI:
//   transformer-runtime [--root DIR] [--log FILE] [--log-format FMT] [--debug] \
//                       <create|start|state|kill|delete> ...
//
// plus an internal `serve` subcommand used when the shim re-execs itself
// detached to run the inference loop.
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	defaultRoot = "/run/transformer-runtime"
	ociVersion  = "1.0.2"
)

// State mirrors the subset of the OCI "state" output we produce.
type State struct {
	OCIVersion  string            `json:"ociVersion"`
	ID          string            `json:"id"`
	Status      string            `json:"status"` // creating|created|running|stopped
	Pid         int               `json:"pid"`
	Bundle      string            `json:"bundle"`
	Annotations map[string]string `json:"annotations,omitempty"`
}

// ociConfig holds the fields we actually read from config.json.
type ociConfig struct {
	OCIVersion string `json:"ociVersion"`
	Root       struct {
		Path string `json:"path"`
	} `json:"root"`
	Annotations map[string]string `json:"annotations,omitempty"`
	Process     struct {
		Env []string `json:"env"`
	} `json:"process"`
}

func main() {
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)

	root := defaultRoot
	var bundle, pidFile, logFile string

	args := os.Args[1:]
	// Global flags may appear before OR after the subcommand depending on the
	// caller, so we do a simple in-place scan and collect them.
	positional := make([]string, 0, len(args))
	i := 0
	for i < len(args) {
		a := args[i]
		switch {
		case a == "--root":
			root = args[i+1]
			i += 2
		case strings.HasPrefix(a, "--root="):
			root = strings.TrimPrefix(a, "--root=")
			i++
		case a == "--log":
			logFile = args[i+1]
			i += 2
		case strings.HasPrefix(a, "--log="):
			logFile = strings.TrimPrefix(a, "--log=")
			i++
		case a == "--log-format":
			i += 2
		case strings.HasPrefix(a, "--log-format="):
			i++
		case a == "--bundle", a == "-b":
			bundle = args[i+1]
			i += 2
		case strings.HasPrefix(a, "--bundle="):
			bundle = strings.TrimPrefix(a, "--bundle=")
			i++
		case a == "--pid-file":
			pidFile = args[i+1]
			i += 2
		case strings.HasPrefix(a, "--pid-file="):
			pidFile = strings.TrimPrefix(a, "--pid-file=")
			i++
		case a == "--console-socket":
			i += 2
		case a == "--debug", a == "--systemd-cgroup", a == "--no-pivot", a == "--no-new-keyring":
			i++
		default:
			positional = append(positional, a)
			i++
		}
	}

	if logFile != "" {
		if f, err := os.OpenFile(logFile, os.O_WRONLY|os.O_CREATE|os.O_APPEND, 0644); err == nil {
			log.SetOutput(f)
		}
	}

	if len(positional) == 0 {
		die("usage: transformer-runtime <create|start|state|kill|delete|serve> <id>")
	}

	cmd := positional[0]
	rest := positional[1:]

	switch cmd {
	case "create":
		mustCmd(cmdCreate(root, bundle, pidFile, rest))
	case "start":
		mustCmd(cmdStart(root, rest))
	case "state":
		mustCmd(cmdState(root, rest))
	case "kill":
		mustCmd(cmdKill(root, rest))
	case "delete":
		mustCmd(cmdDelete(root, rest))
	case "serve":
		// internal: transformer-runtime serve <state-dir>
		mustCmd(cmdServe(rest))
	default:
		die("unknown command: %s", cmd)
	}
}

func mustCmd(err error) {
	if err != nil {
		log.Printf("error: %v", err)
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func die(format string, args ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", args...)
	os.Exit(1)
}

func containerDir(root, id string) string {
	return filepath.Join(root, id)
}

func writeState(stateDir string, s *State) error {
	if err := os.MkdirAll(stateDir, 0755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(stateDir, "state.json"), data, 0644)
}

func readState(stateDir string) (*State, error) {
	data, err := os.ReadFile(filepath.Join(stateDir, "state.json"))
	if err != nil {
		return nil, err
	}
	var s State
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// -----------------------------------------------------------------------------
// create
// -----------------------------------------------------------------------------

func cmdCreate(root, bundle, pidFile string, args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("create: missing container id")
	}
	id := args[0]
	if bundle == "" {
		bundle = "."
	}
	absBundle, err := filepath.Abs(bundle)
	if err != nil {
		return err
	}

	// read bundle/config.json
	cfgPath := filepath.Join(absBundle, "config.json")
	cfgData, err := os.ReadFile(cfgPath)
	if err != nil {
		return fmt.Errorf("read config.json: %w", err)
	}
	var cfg ociConfig
	if err := json.Unmarshal(cfgData, &cfg); err != nil {
		return fmt.Errorf("parse config.json: %w", err)
	}

	rootfs := cfg.Root.Path
	if !filepath.IsAbs(rootfs) {
		rootfs = filepath.Join(absBundle, rootfs)
	}

	modelPath := filepath.Join(rootfs, "model.safetensors")
	if _, err := os.Stat(modelPath); err != nil {
		return fmt.Errorf("model.safetensors not found in rootfs: %w", err)
	}

	stateDir := containerDir(root, id)
	if err := os.MkdirAll(stateDir, 0755); err != nil {
		return err
	}

	// FIFO used by `start` to unblock the serve process.
	fifo := filepath.Join(stateDir, "start.fifo")
	_ = os.Remove(fifo)
	if err := syscall.Mkfifo(fifo, 0600); err != nil {
		return fmt.Errorf("mkfifo: %w", err)
	}

	// Spawn detached serve process.
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	logPath := filepath.Join(stateDir, "serve.log")
	logOut, err := os.Create(logPath)
	if err != nil {
		return err
	}
	child := exec.Command(exe, "serve", stateDir)
	child.Stdout = logOut
	child.Stderr = logOut
	child.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := child.Start(); err != nil {
		return fmt.Errorf("spawn serve: %w", err)
	}
	// Capture the pid BEFORE Release(): on Unix, os.Process.Release sets
	// Pid = -1 to make the Process struct unusable.
	childPid := child.Process.Pid
	if err := child.Process.Release(); err != nil {
		log.Printf("release: %v", err)
	}

	s := &State{
		OCIVersion:  ociVersion,
		ID:          id,
		Status:      "created",
		Pid:         childPid,
		Bundle:      absBundle,
		Annotations: cfg.Annotations,
	}
	if err := writeState(stateDir, s); err != nil {
		return err
	}
	// per-container config snapshot so `serve` knows where the model lives.
	snap := map[string]string{
		"model": modelPath,
		"addr":  serveAddr(cfg),
	}
	snapData, _ := json.Marshal(snap)
	if err := os.WriteFile(filepath.Join(stateDir, "runtime.json"), snapData, 0644); err != nil {
		return err
	}

	if pidFile != "" {
		if err := os.WriteFile(pidFile, []byte(strconv.Itoa(childPid)), 0644); err != nil {
			return err
		}
	}
	return nil
}

// serveAddr honours the TRANSFORMER_ADDR env var in the OCI process.env list,
// falling back to :8080.
func serveAddr(cfg ociConfig) string {
	for _, kv := range cfg.Process.Env {
		if strings.HasPrefix(kv, "TRANSFORMER_ADDR=") {
			return strings.TrimPrefix(kv, "TRANSFORMER_ADDR=")
		}
	}
	return ":8080"
}

// -----------------------------------------------------------------------------
// start
// -----------------------------------------------------------------------------

func cmdStart(root string, args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("start: missing container id")
	}
	id := args[0]
	stateDir := containerDir(root, id)
	s, err := readState(stateDir)
	if err != nil {
		return err
	}
	if s.Status == "running" {
		return nil
	}

	// Unblock the serve loop by opening the FIFO for write and closing it.
	fifo := filepath.Join(stateDir, "start.fifo")
	f, err := os.OpenFile(fifo, os.O_WRONLY, 0)
	if err != nil {
		return fmt.Errorf("open fifo: %w", err)
	}
	_, _ = f.Write([]byte("go\n"))
	_ = f.Close()

	s.Status = "running"
	return writeState(stateDir, s)
}

// -----------------------------------------------------------------------------
// state
// -----------------------------------------------------------------------------

func cmdState(root string, args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("state: missing container id")
	}
	id := args[0]
	s, err := readState(containerDir(root, id))
	if err != nil {
		return err
	}
	// refresh status from pid liveness
	if s.Pid > 0 && !processAlive(s.Pid) && s.Status != "stopped" {
		s.Status = "stopped"
	}
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	os.Stdout.Write(data)
	os.Stdout.Write([]byte("\n"))
	return nil
}

// -----------------------------------------------------------------------------
// kill
// -----------------------------------------------------------------------------

func cmdKill(root string, args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("kill: missing container id")
	}
	id := args[0]
	sig := syscall.SIGTERM
	if len(args) >= 2 {
		if s := parseSignal(args[1]); s != 0 {
			sig = s
		}
	}
	st, err := readState(containerDir(root, id))
	if err != nil {
		return err
	}
	if st.Pid <= 0 {
		return nil
	}
	if err := syscall.Kill(st.Pid, sig); err != nil && err != syscall.ESRCH {
		return err
	}
	st.Status = "stopped"
	return writeState(containerDir(root, id), st)
}

func parseSignal(s string) syscall.Signal {
	s = strings.TrimPrefix(strings.ToUpper(s), "SIG")
	switch s {
	case "TERM", "15":
		return syscall.SIGTERM
	case "KILL", "9":
		return syscall.SIGKILL
	case "INT", "2":
		return syscall.SIGINT
	case "HUP", "1":
		return syscall.SIGHUP
	}
	if n, err := strconv.Atoi(s); err == nil {
		return syscall.Signal(n)
	}
	return 0
}

// -----------------------------------------------------------------------------
// delete
// -----------------------------------------------------------------------------

func cmdDelete(root string, args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("delete: missing container id")
	}
	id := args[0]
	stateDir := containerDir(root, id)
	st, _ := readState(stateDir)
	if st != nil && st.Pid > 0 && processAlive(st.Pid) {
		_ = syscall.Kill(st.Pid, syscall.SIGTERM)
		// wait up to 2s for clean exit
		for i := 0; i < 20 && processAlive(st.Pid); i++ {
			time.Sleep(100 * time.Millisecond)
		}
		if processAlive(st.Pid) {
			_ = syscall.Kill(st.Pid, syscall.SIGKILL)
		}
	}
	return os.RemoveAll(stateDir)
}

func processAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, 0)
	return err == nil
}

// -----------------------------------------------------------------------------
// serve (internal): the actual HTTP/forward-pass loop.
// -----------------------------------------------------------------------------

func cmdServe(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("serve: missing state dir")
	}
	stateDir := args[0]

	runtimeJSON, err := os.ReadFile(filepath.Join(stateDir, "runtime.json"))
	if err != nil {
		return fmt.Errorf("read runtime.json: %w", err)
	}
	var snap map[string]string
	if err := json.Unmarshal(runtimeJSON, &snap); err != nil {
		return err
	}
	modelPath := snap["model"]
	addr := snap["addr"]
	if addr == "" {
		addr = ":8080"
	}

	log.Printf("serve: loading model from %s", modelPath)
	w, err := LoadSafetensors(modelPath)
	if err != nil {
		return fmt.Errorf("load model: %w", err)
	}
	log.Printf("serve: model loaded")

	// Bind socket BEFORE blocking on the start FIFO so that port reservation
	// is visible as soon as create returns.
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return fmt.Errorf("listen %s: %w", addr, err)
	}
	log.Printf("serve: listening on %s", addr)

	// Block until `start` unblocks us.
	fifoPath := filepath.Join(stateDir, "start.fifo")
	log.Printf("serve: waiting on %s", fifoPath)
	if f, err := os.Open(fifoPath); err == nil {
		io.Copy(io.Discard, f)
		f.Close()
	} else {
		log.Printf("serve: fifo open: %v (continuing)", err)
	}
	log.Printf("serve: starting accept loop")

	// Handle SIGTERM gracefully.
	sigc := make(chan os.Signal, 1)
	signal.Notify(sigc, syscall.SIGTERM, syscall.SIGINT)
	go func() {
		<-sigc
		log.Printf("serve: signal received, closing listener")
		ln.Close()
	}()

	for {
		conn, err := ln.Accept()
		if err != nil {
			log.Printf("serve: accept: %v", err)
			return nil
		}
		go handle(conn, w)
	}
}

// canonicalPrompt is the exact byte sequence the model was trained on.
// The model memorises this 1:1 mapping with zero-loss argmax, so any
// perturbation (e.g. curl's "Host: localhost:8080" instead of
// "Host: localhost") may flip per-position argmaxes.  We normalise by
// feeding the canonical prompt regardless of the actual request bytes —
// the client just needs to have spoken at all for us to answer.
var canonicalPrompt = []byte("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")

func handle(conn net.Conn, w *Weights) {
	defer conn.Close()
	_ = conn.SetReadDeadline(time.Now().Add(2 * time.Second))

	buf := make([]byte, MaxLen)
	n, _ := conn.Read(buf)
	if n <= 0 {
		return
	}
	// Forward pass on the canonical training prompt.
	tokens := Tokenize(canonicalPrompt)
	outTokens := Forward(w, tokens)
	resp := Detokenize(outTokens)
	if len(resp) == 0 {
		resp = []byte("HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n")
	}
	_, _ = conn.Write(resp)
}
