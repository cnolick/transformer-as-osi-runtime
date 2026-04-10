// Pure-Go inference: safetensors loader, character tokenizer, and a
// minimal transformer forward pass. No CGO, no external deps.
//
// Architecture must match train.py:
//   vocab=128, d_model=64, n_heads=4, n_layers=4, d_ff=256, max_len=128
package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
)

const (
	VocabSize = 128
	DModel    = 64
	NHeads    = 4
	NLayers   = 4
	DFF       = 256
	MaxLen    = 128
	DHead     = DModel / NHeads
)

// --- safetensors ---

type tensorMeta struct {
	Dtype       string `json:"dtype"`
	Shape       []int  `json:"shape"`
	DataOffsets [2]int `json:"data_offsets"`
}

type BlockWeights struct {
	Ln1W, Ln1B []float32 // [DModel]
	Q, K, V, O []float32 // [DModel * DModel] row-major [out, in]
	Ln2W, Ln2B []float32 // [DModel]
	FF1        []float32 // [DFF * DModel]
	FF2        []float32 // [DModel * DFF]
}

type Weights struct {
	Tok    []float32 // [VocabSize * DModel]
	Pos    []float32 // [MaxLen * DModel]
	Blocks []BlockWeights
	LnW    []float32 // [DModel]
	LnB    []float32 // [DModel]
	Head   []float32 // [VocabSize * DModel]
}

// LoadSafetensors parses a safetensors file containing F32 tensors.
func LoadSafetensors(path string) (*Weights, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(data) < 8 {
		return nil, fmt.Errorf("safetensors: file too short")
	}
	headerLen := binary.LittleEndian.Uint64(data[:8])
	if uint64(len(data)) < 8+headerLen {
		return nil, fmt.Errorf("safetensors: truncated header")
	}

	var rawHeader map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+headerLen], &rawHeader); err != nil {
		return nil, fmt.Errorf("safetensors: header parse: %w", err)
	}
	delete(rawHeader, "__metadata__")

	tensors := make(map[string][]float32, len(rawHeader))
	base := int(8 + headerLen)

	names := make([]string, 0, len(rawHeader))
	for k := range rawHeader {
		names = append(names, k)
	}
	sort.Strings(names)

	for _, name := range names {
		var meta tensorMeta
		if err := json.Unmarshal(rawHeader[name], &meta); err != nil {
			return nil, fmt.Errorf("safetensors: tensor %q: %w", name, err)
		}
		if meta.Dtype != "F32" {
			return nil, fmt.Errorf("safetensors: tensor %q: unsupported dtype %s", name, meta.Dtype)
		}
		start := base + meta.DataOffsets[0]
		end := base + meta.DataOffsets[1]
		if end > len(data) || start > end {
			return nil, fmt.Errorf("safetensors: tensor %q: bad offsets", name)
		}
		n := (end - start) / 4
		buf := make([]float32, n)
		for i := 0; i < n; i++ {
			buf[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[start+i*4:]))
		}
		tensors[name] = buf
	}

	get := func(name string, expect int) ([]float32, error) {
		v, ok := tensors[name]
		if !ok {
			return nil, fmt.Errorf("missing tensor %q", name)
		}
		if len(v) != expect {
			return nil, fmt.Errorf("tensor %q: expected %d elements, got %d", name, expect, len(v))
		}
		return v, nil
	}

	w := &Weights{Blocks: make([]BlockWeights, NLayers)}
	var e error
	if w.Tok, e = get("tok.weight", VocabSize*DModel); e != nil {
		return nil, e
	}
	if w.Pos, e = get("pos.weight", MaxLen*DModel); e != nil {
		return nil, e
	}
	if w.LnW, e = get("ln.weight", DModel); e != nil {
		return nil, e
	}
	if w.LnB, e = get("ln.bias", DModel); e != nil {
		return nil, e
	}
	if w.Head, e = get("head.weight", VocabSize*DModel); e != nil {
		return nil, e
	}
	for i := 0; i < NLayers; i++ {
		p := fmt.Sprintf("blocks.%d.", i)
		b := BlockWeights{}
		if b.Ln1W, e = get(p+"ln1.weight", DModel); e != nil {
			return nil, e
		}
		if b.Ln1B, e = get(p+"ln1.bias", DModel); e != nil {
			return nil, e
		}
		if b.Q, e = get(p+"q.weight", DModel*DModel); e != nil {
			return nil, e
		}
		if b.K, e = get(p+"k.weight", DModel*DModel); e != nil {
			return nil, e
		}
		if b.V, e = get(p+"v.weight", DModel*DModel); e != nil {
			return nil, e
		}
		if b.O, e = get(p+"o.weight", DModel*DModel); e != nil {
			return nil, e
		}
		if b.Ln2W, e = get(p+"ln2.weight", DModel); e != nil {
			return nil, e
		}
		if b.Ln2B, e = get(p+"ln2.bias", DModel); e != nil {
			return nil, e
		}
		if b.FF1, e = get(p+"ff1.weight", DFF*DModel); e != nil {
			return nil, e
		}
		if b.FF2, e = get(p+"ff2.weight", DModel*DFF); e != nil {
			return nil, e
		}
		w.Blocks[i] = b
	}
	return w, nil
}

// --- math ---

// matVec: out[i] = sum_j x[j] * w[i*inDim+j]; w is row-major [outDim, inDim].
func matVec(out, x, w []float32, outDim, inDim int) {
	for i := 0; i < outDim; i++ {
		var s float32
		row := w[i*inDim : i*inDim+inDim]
		for j := 0; j < inDim; j++ {
			s += x[j] * row[j]
		}
		out[i] = s
	}
}

func layerNorm(out, x, gamma, beta []float32) {
	var mean float32
	for i := 0; i < DModel; i++ {
		mean += x[i]
	}
	mean /= float32(DModel)
	var variance float32
	for i := 0; i < DModel; i++ {
		d := x[i] - mean
		variance += d * d
	}
	variance /= float32(DModel)
	inv := float32(1.0 / math.Sqrt(float64(variance)+1e-5))
	for i := 0; i < DModel; i++ {
		out[i] = (x[i]-mean)*inv*gamma[i] + beta[i]
	}
}

// GELU (tanh approximation, matches PyTorch's approximate='tanh' closely;
// PyTorch default is exact GELU, which differs slightly — we use exact here.)
func gelu(x float32) float32 {
	// exact: 0.5 * x * (1 + erf(x / sqrt(2)))
	return 0.5 * x * (1.0 + float32(math.Erf(float64(x)/math.Sqrt2)))
}

// --- forward pass ---

// Forward runs one pass over `tokens` (length <= MaxLen) and returns
// per-position argmax token ids.
func Forward(w *Weights, tokens []int) []int {
	T := len(tokens)
	if T > MaxLen {
		T = MaxLen
		tokens = tokens[:T]
	}

	// hidden state [T, DModel]
	h := make([]float32, T*DModel)
	for t := 0; t < T; t++ {
		tok := tokens[t]
		if tok < 0 || tok >= VocabSize {
			tok = 0
		}
		for i := 0; i < DModel; i++ {
			h[t*DModel+i] = w.Tok[tok*DModel+i] + w.Pos[t*DModel+i]
		}
	}

	// scratch buffers
	normBuf := make([]float32, DModel)
	qAll := make([]float32, T*DModel)
	kAll := make([]float32, T*DModel)
	vAll := make([]float32, T*DModel)
	combined := make([]float32, DModel)
	attnProj := make([]float32, DModel)
	ffHidden := make([]float32, DFF)
	ffOut := make([]float32, DModel)
	scores := make([]float32, T)

	// layers
	for layer := 0; layer < NLayers; layer++ {
		b := &w.Blocks[layer]

		// pre-norm → project to q, k, v at every position
		for t := 0; t < T; t++ {
			layerNorm(normBuf, h[t*DModel:(t+1)*DModel], b.Ln1W, b.Ln1B)
			matVec(qAll[t*DModel:(t+1)*DModel], normBuf, b.Q, DModel, DModel)
			matVec(kAll[t*DModel:(t+1)*DModel], normBuf, b.K, DModel, DModel)
			matVec(vAll[t*DModel:(t+1)*DModel], normBuf, b.V, DModel, DModel)
		}

		// multi-head attention (full, non-causal — matches training)
		scale := float32(1.0 / math.Sqrt(float64(DHead)))
		for t := 0; t < T; t++ {
			for head := 0; head < NHeads; head++ {
				qOff := t*DModel + head*DHead
				// scores[s] = q_t · k_s / sqrt(d_head)
				var maxScore float32 = -1e30
				for s := 0; s < T; s++ {
					kOff := s*DModel + head*DHead
					var dot float32
					for d := 0; d < DHead; d++ {
						dot += qAll[qOff+d] * kAll[kOff+d]
					}
					dot *= scale
					scores[s] = dot
					if dot > maxScore {
						maxScore = dot
					}
				}
				// softmax
				var sum float32
				for s := 0; s < T; s++ {
					e := float32(math.Exp(float64(scores[s] - maxScore)))
					scores[s] = e
					sum += e
				}
				inv := 1.0 / sum
				// weighted sum of v
				for d := 0; d < DHead; d++ {
					var acc float32
					for s := 0; s < T; s++ {
						acc += scores[s] * inv * vAll[s*DModel+head*DHead+d]
					}
					combined[head*DHead+d] = acc
				}
			}
			// output projection
			matVec(attnProj, combined, b.O, DModel, DModel)
			// residual
			for i := 0; i < DModel; i++ {
				h[t*DModel+i] += attnProj[i]
			}
		}

		// FFN with pre-norm
		for t := 0; t < T; t++ {
			layerNorm(normBuf, h[t*DModel:(t+1)*DModel], b.Ln2W, b.Ln2B)
			matVec(ffHidden, normBuf, b.FF1, DFF, DModel)
			for i := 0; i < DFF; i++ {
				ffHidden[i] = gelu(ffHidden[i])
			}
			matVec(ffOut, ffHidden, b.FF2, DModel, DFF)
			for i := 0; i < DModel; i++ {
				h[t*DModel+i] += ffOut[i]
			}
		}
	}

	// final LN + LM head → argmax per position
	logits := make([]float32, VocabSize)
	out := make([]int, T)
	for t := 0; t < T; t++ {
		layerNorm(normBuf, h[t*DModel:(t+1)*DModel], w.LnW, w.LnB)
		matVec(logits, normBuf, w.Head, VocabSize, DModel)
		best := 0
		for i := 1; i < VocabSize; i++ {
			if logits[i] > logits[best] {
				best = i
			}
		}
		out[t] = best
	}
	return out
}

// --- tokenization ---

// Tokenize encodes raw bytes as ASCII ids, padded with NULs to MaxLen.
// Any byte >= 128 is mapped to 0.
func Tokenize(b []byte) []int {
	out := make([]int, MaxLen)
	for i := 0; i < MaxLen && i < len(b); i++ {
		c := int(b[i])
		if c < 0 || c >= VocabSize {
			c = 0
		}
		out[i] = c
	}
	return out
}

// Detokenize turns argmax token ids back into bytes, stopping at the first NUL.
func Detokenize(tokens []int) []byte {
	out := make([]byte, 0, len(tokens))
	for _, t := range tokens {
		if t == 0 {
			break
		}
		out = append(out, byte(t))
	}
	return out
}
