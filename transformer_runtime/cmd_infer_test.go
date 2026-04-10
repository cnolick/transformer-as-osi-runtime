package main

import (
	"os"
	"testing"
)

// TestRealModelExactPrompt loads the real trained model and runs Forward on
// the exact training prompt. This isolates numerical drift (Go vs PyTorch)
// from input sensitivity.
//
// Skipped if model.safetensors isn't present.
func TestRealModelExactPrompt(t *testing.T) {
	path := "../model.safetensors"
	if _, err := os.Stat(path); err != nil {
		t.Skip("no trained model at ../model.safetensors")
	}
	w, err := LoadSafetensors(path)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	prompt := []byte("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
	tokens := Tokenize(prompt)
	out := Forward(w, tokens)
	resp := Detokenize(out)
	t.Logf("response (%d bytes):\n%s", len(resp), string(resp))

	expected := "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 31\r\nConnection: close\r\n\r\n<html><body>Hello</body></html>"
	if string(resp) == expected {
		t.Logf("EXACT MATCH")
	} else {
		// count mismatches
		mismatches := 0
		n := len(resp)
		if len(expected) < n {
			n = len(expected)
		}
		for i := 0; i < n; i++ {
			if resp[i] != expected[i] {
				mismatches++
			}
		}
		mismatches += (len(expected) - n) + (len(resp) - n)
		t.Errorf("mismatches=%d / expected_len=%d\nexpected: %q\n     got: %q",
			mismatches, len(expected), expected, string(resp))
	}
}
