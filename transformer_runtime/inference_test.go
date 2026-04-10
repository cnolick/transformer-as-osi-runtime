package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

// synthSafetensors writes a safetensors file with small random weights that
// exactly matches the layout train.py produces. This lets us unit-test the
// Go loader + forward pass without needing PyTorch.
func synthSafetensors(t *testing.T, path string) {
	t.Helper()
	rng := rand.New(rand.NewSource(1))

	type tensor struct {
		name  string
		shape []int
	}

	tensors := []tensor{
		{"tok.weight", []int{VocabSize, DModel}},
		{"pos.weight", []int{MaxLen, DModel}},
		{"ln.weight", []int{DModel}},
		{"ln.bias", []int{DModel}},
		{"head.weight", []int{VocabSize, DModel}},
	}
	for i := 0; i < NLayers; i++ {
		p := fmt.Sprintf("blocks.%d.", i)
		tensors = append(tensors,
			tensor{p + "ln1.weight", []int{DModel}},
			tensor{p + "ln1.bias", []int{DModel}},
			tensor{p + "q.weight", []int{DModel, DModel}},
			tensor{p + "k.weight", []int{DModel, DModel}},
			tensor{p + "v.weight", []int{DModel, DModel}},
			tensor{p + "o.weight", []int{DModel, DModel}},
			tensor{p + "ln2.weight", []int{DModel}},
			tensor{p + "ln2.bias", []int{DModel}},
			tensor{p + "ff1.weight", []int{DFF, DModel}},
			tensor{p + "ff2.weight", []int{DModel, DFF}},
		)
	}

	// Build header (note: we sort by name in train.py; match that here so
	// data_offsets are contiguous.)
	type meta struct {
		Dtype       string `json:"dtype"`
		Shape       []int  `json:"shape"`
		DataOffsets [2]int `json:"data_offsets"`
	}
	header := map[string]meta{}
	names := make([]string, 0, len(tensors))
	shapes := map[string][]int{}
	for _, t := range tensors {
		names = append(names, t.name)
		shapes[t.name] = t.shape
	}
	// mirror sorted order
	sortStrings(names)
	offset := 0
	var payload bytes.Buffer
	for _, name := range names {
		shape := shapes[name]
		n := 1
		for _, d := range shape {
			n *= d
		}
		nbytes := n * 4
		header[name] = meta{"F32", shape, [2]int{offset, offset + nbytes}}
		offset += nbytes
		for i := 0; i < n; i++ {
			// small random values — we only care that the forward pass
			// doesn't NaN/overflow; initialisation "looks like" PyTorch
			// default (LeCun-ish) for the chosen dims.
			v := float32((rng.Float64() - 0.5) * 0.1)
			var buf [4]byte
			binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
			payload.Write(buf[:])
		}
	}

	headerJSON, _ := json.Marshal(header)
	// pad to 8-byte boundary to mirror train.py
	for len(headerJSON)%8 != 0 {
		headerJSON = append(headerJSON, ' ')
	}

	var out bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerJSON)))
	out.Write(lenBuf[:])
	out.Write(headerJSON)
	out.Write(payload.Bytes())

	if err := os.WriteFile(path, out.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}
}

// tiny insertion sort so we don't pull in "sort" at file level;
// the test file already uses encoding/json etc so importing sort is fine —
// using it here to keep this helper self-contained.
func sortStrings(s []string) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j-1] > s[j]; j-- {
			s[j-1], s[j] = s[j], s[j-1]
		}
	}
}

func TestLoadAndForward(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "m.safetensors")
	synthSafetensors(t, path)

	w, err := LoadSafetensors(path)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if len(w.Tok) != VocabSize*DModel {
		t.Fatalf("tok.weight size: got %d", len(w.Tok))
	}
	if len(w.Blocks) != NLayers {
		t.Fatalf("blocks: got %d", len(w.Blocks))
	}

	req := []byte("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
	tokens := Tokenize(req)
	out := Forward(w, tokens)
	if len(out) != MaxLen {
		t.Fatalf("output length: got %d want %d", len(out), MaxLen)
	}
	for i, tok := range out {
		if tok < 0 || tok >= VocabSize {
			t.Fatalf("position %d: token %d out of range", i, tok)
		}
	}
	// Detokenize should not panic and should return at most MaxLen bytes.
	got := Detokenize(out)
	if len(got) > MaxLen {
		t.Fatalf("detokenized length: %d", len(got))
	}
}

func TestTokenizeRoundTrip(t *testing.T) {
	in := []byte("HTTP/1.1 200 OK\r\n")
	toks := Tokenize(in)
	if len(toks) != MaxLen {
		t.Fatalf("len: %d", len(toks))
	}
	got := Detokenize(toks)
	if !bytes.Equal(got, in) {
		t.Fatalf("round trip: got %q want %q", got, in)
	}
}
