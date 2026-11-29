package chatcompletions

import (
	"fmt"
	"testing"

	pluginapi "github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"

	"ollama-cliproxyapi/internal/errclass"
)

// The upstream Ollama Chat Completions endpoint validates reasoning_effort
// model-side (docs.ollama.com /api/openai-compatibility, verified 2026-11):
// "none" is the universal off-state request, "minimal" was outright
// rejected by earlier builds (ollama#17140) and is only a compatibility
// alias today, "auto" has no wire spelling, and declared capabilities
// without an off state get the weakest enabled level instead. Every
// emission point into a CC request body must therefore translate into the
// Ollama vocabulary (thinking.UpstreamChatEffort).

func TestBuildRequestClaudeSmallBudgetNotMinimal(t *testing.T) {
	// budget <= 512 maps to "minimal" in the canonical threshold table;
	// "minimal" was outright rejected by earlier Ollama builds and is only
	// a compatibility alias today, so the CC boundary must emit "low" —
	// the one level every Ollama model accepts.
	body := `{"model":"x","max_tokens":64,"thinking":{"type":"enabled","budget_tokens":256}}`
	out, eErr := BuildRequest("m", "claude", []byte(body), nil)
	m := decodeOut(t, out, eErr)
	if m["reasoning_effort"] != "low" {
		t.Fatalf("reasoning_effort = %v, want low (upstream has no minimal)", m["reasoning_effort"])
	}
}

func TestBuildRequestResponsesEffortVocabulary(t *testing.T) {
	cases := []struct {
		name    string
		ts      *pluginapi.ThinkingSupport
		effort  string
		want    any // string value, or nil for "field omitted"
		wantErr bool
	}{
		{"minimal becomes low", nil, "minimal", "low", false},
		{"none forwards (Ollama accepts it for unknown capability)", nil, "none", "none", false},
		{"off maps to the Ollama none spelling", nil, "off", "none", false},
		{"none stays none when model can turn thinking off", &pluginapi.ThinkingSupport{
			ZeroAllowed: true, Levels: []string{"none", "low", "high"},
		}, "none", "none", false},
		{"off member in declared levels counts", &pluginapi.ThinkingSupport{
			Levels: []string{"off", "low", "high"},
		}, "off", "none", false},
		// The Responses leg runs the shared admission kernel first: a
		// declared capability without an off state rejects "none" to the
		// client before any translation (ValidateEffort semantics).
		{"declared without off rejects none", &pluginapi.ThinkingSupport{
			Levels: []string{"low", "high"},
		}, "none", nil, true},
		{"auto omitted (model default)", nil, "auto", nil, false},
		{"xhigh verbatim (Ollama resolves it model-side)", nil, "xhigh", "xhigh", false},
		{"max verbatim", nil, "max", "max", false},
		{"case folded", nil, "High", "high", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := fmt.Sprintf(
				`{"model":"x","input":[{"type":"message","role":"user","content":"hi"}],"reasoning":{"effort":%q}}`,
				tc.effort)
			out, eErr := BuildRequest("m", "openai-response", []byte(body), tc.ts)
			if tc.wantErr {
				if eErr == nil || eErr.Class != errclass.ClassUnsupported {
					t.Fatalf("want ClassUnsupported rejection, got out=%s err=%+v", string(out), eErr)
				}
				return
			}
			m := decodeOut(t, out, eErr)
			got, present := m["reasoning_effort"]
			if tc.want == nil {
				if present {
					t.Fatalf("reasoning_effort = %v, want the field omitted", got)
				}
				return
			}
			if got != tc.want {
				t.Fatalf("reasoning_effort = %v, want %q", got, tc.want)
			}
		})
	}
}

func TestBuildRequestOpenAIEffortPassthroughVocabulary(t *testing.T) {
	cases := []struct {
		name  string
		ts    *pluginapi.ThinkingSupport
		value string // raw reasoning_effort value in the client body
		want  any    // expected translated value, or nil for "field removed"
	}{
		{"minimal becomes low", nil, `"minimal"`, "low"},
		{"none forwards (Ollama accepts it for unknown capability)", nil, `"none"`, "none"},
		{"none falls back to low when declared without off", &pluginapi.ThinkingSupport{
			Levels: []string{"low", "high"},
		}, `"none"`, "low"},
		{"none stays none when model can turn thinking off", &pluginapi.ThinkingSupport{
			ZeroAllowed: true, Levels: []string{"none", "low", "high"},
		}, `"none"`, "none"},
		{"auto removed", nil, `"auto"`, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := fmt.Sprintf(
				`{"model":"m","reasoning_effort":%s,"messages":[{"role":"user","content":"hi"}]}`,
				tc.value)
			out, eErr := BuildRequest("m", "openai", []byte(body), tc.ts)
			if eErr != nil {
				t.Fatalf("unexpected error: %v", eErr)
			}
			m := decodeOut(t, out, eErr)
			got, present := m["reasoning_effort"]
			if tc.want == nil {
				if present {
					t.Fatalf("reasoning_effort = %v, want the field removed", got)
				}
				return
			}
			if got != tc.want {
				t.Fatalf("reasoning_effort = %v, want %q", got, tc.want)
			}
		})
	}
}

func TestBuildRequestOpenAIEffortVerbatimPassthrough(t *testing.T) {
	// Supported upstream values keep the byte-identical fast path, and
	// non-string values are forwarded untouched.
	body := `{"model":"m","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}`
	out, eErr := BuildRequest("m", "openai", []byte(body), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	if string(out) != body {
		t.Fatalf("supported effort must pass through unchanged, got: %s", string(out))
	}
	body2 := `{"model":"m","reasoning_effort":true,"messages":[{"role":"user","content":"hi"}]}`
	out2, eErr := BuildRequest("m", "openai", []byte(body2), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	m := decodeOut(t, out2, eErr)
	if m["reasoning_effort"] != true {
		t.Fatalf("non-string effort altered: %v", m["reasoning_effort"])
	}
}

// The declared-capability path can also resolve off ("none"); the CC
// boundary must still emit Ollama's off-state spelling "none".
func TestBuildRequestClaudeZeroAllowedEmitsNone(t *testing.T) {
	ts := &pluginapi.ThinkingSupport{
		ZeroAllowed: true, Levels: []string{"none", "low", "high"},
	}
	out, eErr := BuildRequest("m", "claude",
		[]byte(`{"model":"x","max_tokens":64,"thinking":{"type":"disabled"}}`), ts)
	m := decodeOut(t, out, eErr)
	if _, ok := m["reasoning_effort"]; ok {
		t.Fatalf("disabled thinking must not set reasoning_effort: %v", m)
	}
	out2, eErr := BuildRequest("m", "claude",
		[]byte(`{"model":"x","max_tokens":64,"thinking":{"type":"enabled","budget_tokens":0}}`), ts)
	m2 := decodeOut(t, out2, eErr)
	if m2["reasoning_effort"] != "none" {
		t.Fatalf("reasoning_effort = %v, want none (Ollama off-state spelling)", m2["reasoning_effort"])
	}
}
