package chatcompletions

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
	"ollama-cliproxyapi/internal/adapter/shared"
	"ollama-cliproxyapi/internal/errclass"
)

func decodeOut(t *testing.T, out []byte, eErr *errclass.Error) map[string]any {
	t.Helper()
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	var m map[string]any
	if err := json.Unmarshal(out, &m); err != nil {
		t.Fatalf("output is not JSON: %v", err)
	}
	return m
}

func mustBuild(t *testing.T, sourceFormat, body string, ts *pluginapi.ThinkingSupport) map[string]any {
	t.Helper()
	out, eErr := BuildRequest("m", sourceFormat, []byte(body), ts)
	return decodeOut(t, out, eErr)
}

func TestAuthHeaders(t *testing.T) {
	h := AuthHeaders("sk-test")
	if got := h.Get("Authorization"); got != "Bearer sk-test" {
		t.Fatalf("got %q", got)
	}
}

func TestBuildRequestUnsupportedFormat(t *testing.T) {
	_, eErr := BuildRequest("m", "grpc", []byte(`{}`), nil)
	if eErr == nil || eErr.Class != errclass.ClassUnsupported {
		t.Fatalf("want ClassUnsupported, got %+v", eErr)
	}
}

func TestBuildRequestOpenAI(t *testing.T) {
	body := `{"model":"pub/glm","messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":32}`
	m := mustBuild(t, "openai", body, nil)
	if m["model"] != "m" || m["stream"] != true || m["max_tokens"] != float64(32) {
		t.Fatalf("passthrough broken: %v", m)
	}
	msgs := m["messages"].([]any)
	if len(msgs) != 1 {
		t.Fatalf("messages changed: %v", msgs)
	}
	if _, eErr := BuildRequest("m", "openai", []byte(`{`), nil); eErr == nil || eErr.Class != errclass.ClassTranslation {
		t.Fatalf("want ClassTranslation, got %+v", eErr)
	}
}

func TestBuildRequest_OpenAISanitizeThinking(t *testing.T) {
	t.Run("untyped thinking metadata stripped", func(t *testing.T) {
		body := `{"model":"other","thinking":{"levels":["low","high","max"]},"messages":[{"role":"user","content":"hi"}],"stream":true}`
		out, eErr := BuildRequest("m", "openai", []byte(body), nil)
		m := decodeOut(t, out, eErr)
		if _, ok := m["thinking"]; ok {
			t.Fatalf("thinking should be stripped: %v", m)
		}
		if m["model"] != "m" || m["stream"] != true {
			t.Fatalf("expected fields missing or wrong: %v", m)
		}
		msgs, ok := m["messages"].([]any)
		if !ok || len(msgs) != 1 {
			t.Fatalf("messages altered: %v", m["messages"])
		}

		bodySameModel := `{"model":"m","thinking":{"levels":["low","high","max"]},"stream":true}`
		outSame, eErrSame := BuildRequest("m", "openai", []byte(bodySameModel), nil)
		mSame := decodeOut(t, outSame, eErrSame)
		if _, ok := mSame["thinking"]; ok {
			t.Fatalf("thinking should be stripped even if model matches: %v", mSame)
		}
		if mSame["model"] != "m" || mSame["stream"] != true {
			t.Fatalf("fields corrupted: %v", mSame)
		}
	})

	t.Run("non-object or malformed thinking stripped", func(t *testing.T) {
		cases := []struct {
			name     string
			thinking string
		}{
			{"string fast", `"fast"`},
			{"number 123", `123`},
			{"array low", `["low"]`},
			{"boolean true", `true`},
			{"null value", `null`},
			{"type is number", `{"type": 123}`},
			{"type is null", `{"type": null}`},
			{"type is array", `{"type": ["enabled"]}`},
			{"type is empty string", `{"type": ""}`},
			{"type is whitespace", `{"type": "   "}`},
			{"empty object", `{}`},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				body := fmt.Sprintf(`{"model":"other","thinking":%s,"stream":true}`, tc.thinking)
				out, eErr := BuildRequest("m", "openai", []byte(body), nil)
				m := decodeOut(t, out, eErr)
				if _, ok := m["thinking"]; ok {
					t.Fatalf("%s: thinking should be stripped, got %v", tc.name, m["thinking"])
				}
				if m["model"] != "m" || m["stream"] != true {
					t.Fatalf("%s: fields altered: %v", tc.name, m)
				}
			})
		}
	})

	t.Run("valid thinking object preserved", func(t *testing.T) {
		cases := []struct {
			name     string
			model    string
			thinking string
		}{
			{"enabled with budget model rewrite", "old-model", `{"type":"enabled","budget_tokens":1024}`},
			{"enabled with budget same model", "m", `{"type":"enabled","budget_tokens":1024}`},
			{"disabled same model", "m", `{"type":"disabled"}`},
			{"disabled model rewrite", "old-model", `{"type":"disabled"}`},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				body := fmt.Sprintf(`{"model":%q,"thinking":%s,"stream":true,"stream_options":{"include_usage":true}}`, tc.model, tc.thinking)
				out, eErr := BuildRequest("m", "openai", []byte(body), nil)
				if eErr != nil {
					t.Fatalf("unexpected error: %v", eErr)
				}
				if tc.model == "m" && string(out) != body {
					t.Fatalf("expected raw body passthrough, got: %s", string(out))
				}
				m := decodeOut(t, out, eErr)
				if m["model"] != "m" {
					t.Fatalf("model = %v, want m", m["model"])
				}
				th, ok := m["thinking"].(map[string]any)
				if !ok {
					t.Fatalf("thinking missing or not object: %v", m["thinking"])
				}
				if strings.Contains(tc.name, "enabled") {
					if th["type"] != "enabled" || th["budget_tokens"] != float64(1024) {
						t.Fatalf("thinking object content corrupted: %v", th)
					}
				} else {
					if th["type"] != "disabled" {
						t.Fatalf("thinking object content corrupted: %v", th)
					}
				}
			})
		}
	})

	t.Run("reasoning_effort preserved without thinking", func(t *testing.T) {
		body := `{"model":"old-model","reasoning_effort":"high","messages":[{"role":"user","content":"hello"}]}`
		out, eErr := BuildRequest("m", "openai", []byte(body), nil)
		m := decodeOut(t, out, eErr)
		if m["model"] != "m" {
			t.Fatalf("model = %v, want m", m["model"])
		}
		if m["reasoning_effort"] != "high" {
			t.Fatalf("reasoning_effort = %v, want high", m["reasoning_effort"])
		}
		if _, ok := m["thinking"]; ok {
			t.Fatalf("thinking should not be present: %v", m)
		}

		bodySame := `{"model":"m","reasoning_effort":"high"}`
		outSame, eErrSame := BuildRequest("m", "openai", []byte(bodySame), nil)
		if eErrSame != nil {
			t.Fatalf("unexpected error: %v", eErrSame)
		}
		if string(outSame) != bodySame {
			t.Fatalf("expected raw body passthrough, got: %s", string(outSame))
		}
	})

	t.Run("clean model rewrite without thinking", func(t *testing.T) {
		body := `{"model":"old-model","temperature":0.7}`
		out, eErr := BuildRequest("m", "openai", []byte(body), nil)
		m := decodeOut(t, out, eErr)
		if m["model"] != "m" || m["temperature"] != 0.7 {
			t.Fatalf("model rewrite failed: %v", m)
		}
		if _, ok := m["thinking"]; ok {
			t.Fatalf("thinking should not be present: %v", m)
		}
	})

	t.Run("nil or empty json handling", func(t *testing.T) {
		if _, eErr := BuildRequest("m", "openai", []byte(""), nil); eErr == nil || eErr.Class != errclass.ClassTranslation {
			t.Fatalf("empty slice: want ClassTranslation, got %+v", eErr)
		}

		outNull, eErrNull := BuildRequest("m", "openai", []byte("null"), nil)
		if eErrNull == nil || eErrNull.Class != errclass.ClassTranslation {
			t.Fatalf("null JSON: want ClassTranslation, got %+v", eErrNull)
		}
		if !strings.Contains(eErrNull.Message, "JSON null is not a valid request") {
			t.Fatalf("null JSON: unexpected error message: %q", eErrNull.Message)
		}
		if outNull != nil {
			t.Fatalf("null JSON: expected nil output, got %s", string(outNull))
		}

		for _, invalid := range []string{"123", `"string"`, `[]`, `true`} {
			if _, eErr := BuildRequest("m", "openai", []byte(invalid), nil); eErr == nil || eErr.Class != errclass.ClassTranslation {
				t.Fatalf("%s: want ClassTranslation, got %+v", invalid, eErr)
			}
		}
	})
}

// TestBuildRequestThinkingEffort proves budget→effort conversion is
// capability-aware (FR-005): tiers beyond the static low/medium/high
// buckets survive when the model declares them.
func TestBuildRequestThinkingEffort(t *testing.T) {
	cases := []struct {
		name   string
		ts     *pluginapi.ThinkingSupport
		budget int64
		want   string
	}{
		{"nil ts small budget anchors low", nil, 1024, "low"},
		{"nil ts mid budget anchors medium", nil, 8192, "medium"},
		{"nil ts huge budget maps unclamped to xhigh", nil, 131072, "xhigh"},
		{"declared xhigh tier preserved", &pluginapi.ThinkingSupport{
			Levels: []string{"low", "medium", "high", "xhigh"}, Max: 64000,
		}, 60000, "xhigh"},
		{"zero allowed picks none", &pluginapi.ThinkingSupport{
			ZeroAllowed: true, Levels: []string{"none", "low", "high"},
		}, 0, "none"},
		{"zero allowed without none falls to lowest", &pluginapi.ThinkingSupport{
			ZeroAllowed: true, Levels: []string{"low", "high"},
		}, 0, "low"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := fmt.Sprintf(
				`{"model":"x","max_tokens":64,"thinking":{"type":"enabled","budget_tokens":%d}}`,
				tc.budget)
			out, eErr := BuildRequest("m", "claude", []byte(body), tc.ts)
			m := decodeOut(t, out, eErr)
			if m["reasoning_effort"] != tc.want {
				t.Fatalf("reasoning_effort=%v want %q", m["reasoning_effort"], tc.want)
			}
		})
	}
	m := mustBuild(t, "claude", `{"max_tokens":64,"thinking":{"type":"disabled"}}`, nil)
	if _, ok := m["reasoning_effort"]; ok {
		t.Fatalf("disabled thinking must not set reasoning_effort: %v", m)
	}
}

func TestBuildRequestClaude(t *testing.T) {
	body := `{
		"model":"x","max_tokens":256,"stream":true,"temperature":0.5,"top_p":0.9,
		"system":[{"type":"text","text":"sys"}],
		"stop_sequences":["END"],
		"messages":[
			{"role":"user","content":"hi"},
			{"role":"assistant","content":[{"type":"text","text":"hey"},{"type":"tool_use","id":"t1","name":"f","input":{"a":1}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"res"},{"type":"text","text":"more"}]},
			{"role":"assistant","content":[{"type":"thinking","thinking":"hmm"},{"type":"tool_use","id":"t2","name":"g"}]}
		],
		"tools":[{"name":"f","description":"d","input_schema":{"type":"object"}}]
	}`
	m := mustBuild(t, "claude", body, nil)
	if m["model"] != "m" || m["stream"] != true || m["max_tokens"] != float64(256) ||
		m["temperature"] != 0.5 || m["top_p"] != 0.9 {
		t.Fatalf("envelope fields wrong: %v", m)
	}
	if fmt.Sprint(m["stop"]) != "[END]" {
		t.Fatalf("stop wrong: %v", m["stop"])
	}
	// The history ends with an unanswered tool_use (t2): the repair
	// synthesizes its result, because upstream rejects an assistant turn
	// whose tool_calls are not all responded to.
	msgs := m["messages"].([]any)
	if len(msgs) != 7 {
		t.Fatalf("want 7 messages, got %d: %v", len(msgs), msgs)
	}
	sys := msgs[0].(map[string]any)
	if sys["role"] != "system" || sys["content"] != "sys" {
		t.Fatalf("system message wrong: %v", sys)
	}
	asst := msgs[2].(map[string]any)
	if asst["role"] != "assistant" || asst["content"] != "hey" {
		t.Fatalf("assistant message wrong: %v", asst)
	}
	calls := asst["tool_calls"].([]any)
	c0 := calls[0].(map[string]any)
	if c0["id"] != "t1" || c0["type"] != "function" {
		t.Fatalf("tool call wrong: %v", c0)
	}
	fn := c0["function"].(map[string]any)
	if fn["name"] != "f" || fn["arguments"] != `{"a":1}` {
		t.Fatalf("tool call function wrong: %v", fn)
	}
	tool := msgs[3].(map[string]any)
	if tool["role"] != "tool" || tool["tool_call_id"] != "t1" || tool["content"] != "res" {
		t.Fatalf("tool result message wrong: %v", tool)
	}
	user := msgs[4].(map[string]any)
	if user["content"] != "more" {
		t.Fatalf("post-result text wrong: %v", user)
	}
	// thinking block dropped, tool_use kept: content null + tool_calls.
	last := msgs[5].(map[string]any)
	if last["role"] != "assistant" || last["content"] != nil {
		t.Fatalf("thinking-only content wrong: %v", last)
	}
	lastCall := last["tool_calls"].([]any)[0].(map[string]any)
	if lastCall["id"] != "t2" || lastCall["function"].(map[string]any)["arguments"] != "{}" {
		t.Fatalf("missing-input tool call wrong: %v", lastCall)
	}
	tools := m["tools"].([]any)
	tl := tools[0].(map[string]any)
	if tl["type"] != "function" {
		t.Fatalf("tool type wrong: %v", tl)
	}
	tlf := tl["function"].(map[string]any)
	if tlf["name"] != "f" || tlf["description"] != "d" ||
		fmt.Sprint(tlf["parameters"]) != "map[type:object]" {
		t.Fatalf("tool function wrong: %v", tlf)
	}
}

func TestBuildRequestClaudeEmptyToolSchema(t *testing.T) {
	m := mustBuild(t, "claude", `{"tools":[{"name":"f"}],"messages":[{"role":"user","content":null}]}`, nil)
	fn := m["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)
	if fmt.Sprint(fn["parameters"]) != "map[properties:map[] type:object]" {
		t.Fatalf("schema default missing: %v", fn)
	}
	if msgs := m["messages"].([]any); len(msgs) != 1 {
		t.Fatalf("want the placeholder user turn for the contentless history: %v", msgs)
	} else if msgs[0].(map[string]any)["content"] != emptyHistoryPlaceholder {
		t.Fatalf("placeholder content wrong: %v", msgs[0])
	}
}

// FR-005 drift fix (shared.ClaudeMaxTokens): an absent or non-positive
// max_tokens defaults to 4096 instead of silently dropping the cap —
// the same policy the Responses leg applies.
func TestBuildRequestClaudeMaxTokensDefault(t *testing.T) {
	for _, body := range []string{
		`{"messages":[]}`,
		`{"max_tokens":0,"messages":[]}`,
		`{"max_tokens":-5,"messages":[]}`,
	} {
		m := mustBuild(t, "claude", body, nil)
		if m["max_tokens"] != float64(4096) {
			t.Fatalf("%s: max_tokens = %v, want 4096", body, m["max_tokens"])
		}
	}
}

func TestBuildRequestClaudeErrors(t *testing.T) {
	cases := []struct{ name, body string }{
		{"malformed json", `{`},
		{"malformed block", `{"messages":[{"role":"user","content":[42]}]}`},
		{"user content wrong shape", `{"messages":[{"role":"user","content":42}]}`},
		{"assistant content wrong shape", `{"messages":[{"role":"assistant","content":42}]}`},
		{"image missing source", `{"messages":[{"role":"user","content":[{"type":"image"}]}]}`},
		{"source not an object", `{"messages":[{"role":"user","content":[{"type":"image","source":"x"}]}]}`},
		{"url source missing url", `{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url"}}]}]}`},
		{"base64 missing data", `{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64"}}]}]}`},
		{"unknown source type", `{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"s3"}}]}]}`},
		{"result bad block type", `{"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[{"type":"video"}]}]}]}`},
		{"result malformed block", `{"messages":[{"role":"user","content":[{"type":"tool_result","content":[42]}]}]}`},
		{"result content wrong shape", `{"messages":[{"role":"user","content":[{"type":"tool_result","content":42}]}]}`},
		{"assistant malformed block", `{"messages":[{"role":"assistant","content":[42]}]}`},
		{"system bad block type", `{"system":[{"type":"doc"}]}`},
		{"system wrong shape", `{"system":123}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, eErr := BuildRequest("m", "claude", []byte(tc.body), nil)
			if eErr == nil || eErr.Class != errclass.ClassTranslation {
				t.Fatalf("want ClassTranslation, got %+v", eErr)
			}
		})
	}
	// Unknown content-block types and unknown roles are
	// unsupported_protocol_or_parameter (FR-009 kernel), matching the
	// Responses route.
	for _, c := range []struct{ name, body, typ string }{
		{"bad user block type", `{"messages":[{"role":"user","content":[{"type":"video"}]}]}`, `"video"`},
		{"bad assistant block type", `{"messages":[{"role":"assistant","content":[{"type":"video"}]}]}`, `"video"`},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, eErr := BuildRequest("m", "claude", []byte(c.body), nil)
			if eErr == nil || eErr.Class != errclass.ClassUnsupported ||
				!strings.Contains(eErr.Message, c.typ) || !strings.Contains(eErr.Message, EndpointPath) {
				t.Fatalf("want ClassUnsupported naming type+endpoint, got %+v", eErr)
			}
		})
	}
	_, eErr := BuildRequest("m", "claude", []byte(`{"messages":[{"role":"robot","content":"x"}]}`), nil)
	if eErr == nil || eErr.Class != errclass.ClassUnsupported ||
		!strings.Contains(eErr.Message, `"robot"`) {
		t.Fatalf("unsupported role: want ClassUnsupported, got %+v", eErr)
	}
}

func TestBuildRequestClaudeImageURLs(t *testing.T) {
	m := mustBuild(t, "claude",
		`{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image","source":{"type":"url","url":"https://x/i.png"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"QUJD"}},{"type":"image","source":{"type":"base64","data":"QUJD"}}]}]}`, nil)
	parts := m["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if len(parts) != 4 || parts[0].(map[string]any)["type"] != "text" {
		t.Fatalf("parts wrong: %v", parts)
	}
	if got := parts[1].(map[string]any)["image_url"].(map[string]any)["url"]; got != "https://x/i.png" {
		t.Fatalf("plain url lost: %v", got)
	}
	if got := parts[2].(map[string]any)["image_url"].(map[string]any)["url"]; got != "data:image/png;base64,QUJD" {
		t.Fatalf("base64 not converted to data URL: %v", got)
	}
	if got := parts[3].(map[string]any)["image_url"].(map[string]any)["url"]; got != "data:application/octet-stream;base64,QUJD" {
		t.Fatalf("missing media_type not defaulted: %v", got)
	}
}

func TestBuildRequestClaudeVariants(t *testing.T) {
	t.Run("string system field", func(t *testing.T) {
		m := mustBuild(t, "claude", `{"system":"plain","messages":[{"role":"user","content":"hi"}]}`, nil)
		sys := m["messages"].([]any)[0].(map[string]any)
		if sys["role"] != "system" || sys["content"] != "plain" {
			t.Fatalf("string system lost: %v", sys)
		}
	})
	t.Run("multi-block system joined with blank lines", func(t *testing.T) {
		m := mustBuild(t, "claude",
			`{"system":[{"type":"text","text":"s1"},{"type":"text","text":"s2"}],"messages":[{"role":"user","content":"hi"}]}`, nil)
		sys := m["messages"].([]any)[0].(map[string]any)
		if sys["role"] != "system" || sys["content"] != "s1\n\ns2" {
			t.Fatalf("system join wrong: %v", sys)
		}
	})
	t.Run("string assistant content", func(t *testing.T) {
		m := mustBuild(t, "claude", `{"messages":[{"role":"assistant","content":"str"}]}`, nil)
		a := m["messages"].([]any)[0].(map[string]any)
		if a["role"] != "assistant" || a["content"] != "str" {
			t.Fatalf("assistant string content lost: %v", a)
		}
	})
	t.Run("thinking-only assistant dropped", func(t *testing.T) {
		m := mustBuild(t, "claude",
			`{"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"hmm"}]}]}`, nil)
		// The turn itself contributes no message; an otherwise-empty
		// history gains the placeholder user turn from the minItems guard.
		assertPlaceholderUserTurn(t, m)
	})
	// FR-005 omission policy parity: redacted_thinking is encrypted
	// reasoning metadata with no Chat Completions representable payload —
	// omitted like plain thinking, never a conversion failure (mirrors the
	// sibling Messages/Responses-route converters).
	t.Run("redacted_thinking omitted alongside thinking", func(t *testing.T) {
		m := mustBuild(t, "claude",
			`{"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"hmm"},{"type":"redacted_thinking","data":"x"},{"type":"text","text":"answer"}]}]}`, nil)
		msgs := m["messages"].([]any)
		if len(msgs) != 1 {
			t.Fatalf("want one assistant message, got %d: %v", len(msgs), msgs)
		}
		a := msgs[0].(map[string]any)
		if a["content"] != "answer" {
			t.Fatalf("thinking blocks not omitted or text lost: %v", a)
		}
	})
	t.Run("redacted_thinking-only assistant dropped", func(t *testing.T) {
		m := mustBuild(t, "claude",
			`{"messages":[{"role":"assistant","content":[{"type":"redacted_thinking","data":"x"}]}]}`, nil)
		// The turn itself has no representable payload and contributes no
		// message; an otherwise-empty history gains the placeholder user
		// turn from the minItems guard instead of "messages": [].
		assertPlaceholderUserTurn(t, m)
	})
	t.Run("tool_result without content", func(t *testing.T) {
		m := mustBuild(t, "claude",
			`{"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t9"}]}]}`, nil)
		// An orphan tool_result (its tool_use_id answers no assistant
		// tool_use in the history) cannot keep role:"tool": upstream
		// resolves a tool message's name through the assistant tool_calls
		// and rejects it ("tool message needs a resolvable tool name").
		// The repair folds it into a user message with the empty-result
		// marker so the output text still rides along.
		folded := m["messages"].([]any)[0].(map[string]any)
		if folded["role"] != "user" {
			t.Fatalf("orphan contentless tool_result kept as tool: %v", folded)
		}
		if folded["content"] != "Tool result was empty." {
			t.Fatalf("contentless fold marker wrong: %v", folded)
		}
	})
	t.Run("tool_result block array content", func(t *testing.T) {
		m := mustBuild(t, "claude",
			`{"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t9","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}]}`, nil)
		tool := m["messages"].([]any)[0].(map[string]any)
		if tool["content"] != "ab" {
			t.Fatalf("block array result not flattened: %v", tool)
		}
	})
	t.Run("tool_result is_error marker", func(t *testing.T) {
		// is_error must survive as the "[error] " prefix like the
		// Responses-route twin (responses/request.go), never silently lost.
		m := mustBuild(t, "claude",
			`{"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t9","content":"boom","is_error":true}]}]}`, nil)
		tool := m["messages"].([]any)[0].(map[string]any)
		if tool["content"] != "[error] boom" {
			t.Fatalf("is_error marker missing: %v", tool)
		}
	})
}

func TestBuildRequestResponses(t *testing.T) {
	body := `{
		"model":"x","max_output_tokens":99,"temperature":0.7,
		"instructions":"be nice",
		"input":[
			{"type":"message","role":"developer","content":"dev"},
			{"type":"message","role":"user","content":[{"type":"input_text","text":"q"},{"type":"input_image","image_url":{"url":"https://x/i.png"}}]},
			{"type":"message","role":"assistant","content":[{"type":"output_text","text":"a"}]},
			{"type":"function_call","call_id":"c1","name":"f","arguments":"{\"x\":1}"},
			{"type":"function_call","call_id":"c2","name":"g","arguments":""},
			{"type":"function_call_output","call_id":"c2","output":"done"},
			{"type":"function_call_output","call_id":"c1","output":"ok"},
			{"type":"reasoning","summary":[]}
		],
		"tools":[{"type":"function","name":"f","description":"d","parameters":{"type":"object"}}],
		"reasoning":{"effort":"HIGH"}
	}`
	m := mustBuild(t, "openai-response", body, nil)
	if m["max_tokens"] != float64(99) || m["reasoning_effort"] != "high" || m["temperature"] != 0.7 {
		t.Fatalf("envelope fields wrong: %v", m)
	}
	msgs := m["messages"].([]any)
	if len(msgs) != 7 {
		t.Fatalf("want 7 messages, got %d: %v", len(msgs), msgs)
	}
	if m0 := msgs[0].(map[string]any); m0["role"] != "system" || m0["content"] != "be nice" {
		t.Fatalf("instructions message wrong: %v", m0)
	}
	if m1 := msgs[1].(map[string]any); m1["role"] != "system" || m1["content"] != "dev" {
		t.Fatalf("developer item wrong: %v", m1)
	}
	user := msgs[2].(map[string]any)["content"].([]any)
	if len(user) != 2 || user[1].(map[string]any)["type"] != "image_url" {
		t.Fatalf("user parts wrong: %v", user)
	}
	if msgs[3].(map[string]any)["content"] != "a" {
		t.Fatalf("assistant item wrong: %v", msgs[3])
	}
	merged := msgs[4].(map[string]any)
	calls := merged["tool_calls"].([]any)
	if merged["role"] != "assistant" || len(calls) != 2 {
		t.Fatalf("consecutive function_calls not merged: %v", merged)
	}
	c1 := calls[0].(map[string]any)
	if c1["id"] != "c1" || c1["function"].(map[string]any)["arguments"] != `{"x":1}` {
		t.Fatalf("first call wrong: %v", c1)
	}
	if calls[1].(map[string]any)["function"].(map[string]any)["arguments"] != "{}" {
		t.Fatalf("empty arguments not defaulted: %v", calls[1])
	}
	outMsg := msgs[6].(map[string]any)
	if outMsg["role"] != "tool" || outMsg["tool_call_id"] != "c1" || outMsg["content"] != "ok" {
		t.Fatalf("function_call_output wrong: %v", outMsg)
	}
	tools := m["tools"].([]any)
	tl := tools[0].(map[string]any)
	if tl["type"] != "function" || tl["function"].(map[string]any)["name"] != "f" {
		t.Fatalf("tool wrapping wrong: %v", tl)
	}
}

func TestBuildRequestResponsesVariants(t *testing.T) {
	t.Run("empty string input yields no messages", func(t *testing.T) {
		m := mustBuild(t, "openai-response", `{"input":""}`, nil)
		// Empty input translates to no messages; the minItems guard
		// substitutes the placeholder user turn so upstream never sees
		// "messages": [] (it 400s that shape).
		assertPlaceholderUserTurn(t, m)
	})
	t.Run("no input and no instructions", func(t *testing.T) {
		m := mustBuild(t, "openai-response", `{}`, nil)
		assertPlaceholderUserTurn(t, m)
	})
	t.Run("string input becomes user message", func(t *testing.T) {
		m := mustBuild(t, "openai-response", `{"input":"hi"}`, nil)
		msgs := m["messages"].([]any)
		if len(msgs) != 1 || msgs[0].(map[string]any)["content"] != "hi" {
			t.Fatalf("wrong: %v", msgs)
		}
	})
	t.Run("function_call_output array of input_text joins", func(t *testing.T) {
		m := mustBuild(t, "openai-response",
			`{"input":[{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},{"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"a"},{"type":"input_text","text":"b"}]}]}`, nil)
		tool := m["messages"].([]any)[1].(map[string]any)
		if tool["role"] != "tool" || tool["tool_call_id"] != "c1" || tool["content"] != "ab" {
			t.Fatalf("array output not flattened: %v", tool)
		}
	})
	// OpenAI Responses compact form (and the pi agent): {role, content}
	// with type omitted defaults to a message. An empty object is skipped.
	t.Run("compact untyped items default to message", func(t *testing.T) {
		m := mustBuild(t, "openai-response",
			`{"input":[{},{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]}`, nil)
		msgs := m["messages"].([]any)
		if len(msgs) != 2 {
			t.Fatalf("want 2 messages, got %d: %v", len(msgs), msgs)
		}
		if msgs[0].(map[string]any)["role"] != "user" || msgs[0].(map[string]any)["content"] != "hi" {
			t.Fatalf("user compact item wrong: %v", msgs[0])
		}
		if msgs[1].(map[string]any)["role"] != "assistant" || msgs[1].(map[string]any)["content"] != "yo" {
			t.Fatalf("assistant compact item wrong: %v", msgs[1])
		}
	})
	t.Run("zero max_output_tokens ignored", func(t *testing.T) {
		m := mustBuild(t, "openai-response", `{"max_output_tokens":0,"input":"hi"}`, nil)
		if _, ok := m["max_tokens"]; ok {
			t.Fatalf("zero max_output_tokens must be omitted: %v", m)
		}
	})
	t.Run("parallel_tool_calls false forwarded", func(t *testing.T) {
		m := mustBuild(t, "openai-response", `{"input":"hi","parallel_tool_calls":false}`, nil)
		if v, ok := m["parallel_tool_calls"].(bool); !ok || v {
			t.Fatalf("false parallel_tool_calls not forwarded: %v", m)
		}
	})
	t.Run("absent parallel_tool_calls omitted", func(t *testing.T) {
		m := mustBuild(t, "openai-response", `{"input":"hi"}`, nil)
		if _, ok := m["parallel_tool_calls"]; ok {
			t.Fatalf("absent parallel_tool_calls must be omitted: %v", m)
		}
	})
	t.Run("plain string image url", func(t *testing.T) {
		m := mustBuild(t, "openai-response",
			`{"input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":"https://x/i.png"}]}]}`, nil)
		content := m["messages"].([]any)[0].(map[string]any)["content"].([]any)
		if content[0].(map[string]any)["image_url"].(map[string]any)["url"] != "https://x/i.png" {
			t.Fatalf("plain-string image_url lost: %v", content)
		}
	})
	t.Run("null message content skipped", func(t *testing.T) {
		m := mustBuild(t, "openai-response",
			`{"input":[{"type":"message","role":"user","content":null},{"type":"message","role":"system","content":null}]}`, nil)
		// Contentless messages contribute nothing to the translation; when
		// that empties the whole history the minItems guard synthesizes the
		// placeholder user turn instead of handing upstream "messages": [].
		assertPlaceholderUserTurn(t, m)
	})
	t.Run("empty string content skipped", func(t *testing.T) {
		m := mustBuild(t, "openai-response",
			`{"input":[{"type":"message","role":"user","content":""}]}`, nil)
		assertPlaceholderUserTurn(t, m)
	})
	t.Run("empty parts array skipped", func(t *testing.T) {
		m := mustBuild(t, "openai-response",
			`{"input":[{"type":"message","role":"user","content":[]}]}`, nil)
		assertPlaceholderUserTurn(t, m)
	})
	t.Run("system text parts joined", func(t *testing.T) {
		m := mustBuild(t, "openai-response",
			`{"input":[{"type":"message","role":"developer","content":[{"type":"input_text","text":"a"},{"type":"output_text","text":"b"}]}]}`, nil)
		sys := m["messages"].([]any)[0].(map[string]any)
		if sys["role"] != "system" || sys["content"] != "ab" {
			t.Fatalf("system parts wrong: %v", sys)
		}
	})
	t.Run("tool parameters anyOf without type gets type object", func(t *testing.T) {
		m := mustBuild(t, "openai-response",
			`{"tools":[{"type":"function","name":"workpool","parameters":{"anyOf":[{"type":"object","properties":{"agent":{"type":"string"}}}]}}],"input":"hi"}`, nil)
		fn := m["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)
		params := fn["parameters"].(map[string]any)
		if params["type"] != "object" {
			t.Fatalf("type = %v", params["type"])
		}
		if _, ok := params["anyOf"]; !ok {
			t.Fatalf("anyOf dropped: %v", params)
		}
	})
	t.Run("tool without parameters gets default schema", func(t *testing.T) {
		m := mustBuild(t, "openai-response",
			`{"tools":[{"type":"function","name":"f"}],"input":"hi"}`, nil)
		fn := m["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)
		if fmt.Sprint(fn["parameters"]) != "map[properties:map[] type:object]" {
			t.Fatalf("schema default missing: %v", fn)
		}
	})
}

func TestBuildRequestResponsesErrors(t *testing.T) {
	cases := []struct{ name, body string }{
		{"malformed json", `{`},
		{"instructions not a string", `{"instructions":5}`},
		{"input wrong shape", `{"input":5}`},
		{"system with image part", `{"input":[{"type":"message","role":"system","content":[{"type":"input_image","image_url":{"url":"https://x"}}]}]}`},
		{"image missing url", `{"input":[{"type":"message","role":"user","content":[{"type":"input_image"}]}]}`},
		{"malformed content", `{"input":[{"type":"message","role":"user","content":{"bad":1}}]}`},
		{"developer content wrong shape", `{"input":[{"type":"message","role":"developer","content":{"bad":1}}]}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, eErr := BuildRequest("m", "openai-response", []byte(tc.body), nil)
			if eErr == nil || eErr.Class != errclass.ClassTranslation {
				t.Fatalf("want ClassTranslation, got %+v", eErr)
			}
		})
	}
	// Unknown roles and content part types are
	// unsupported_protocol_or_parameter (FR-009 kernel), not translation.
	// Unknown input item types are NOT a failure: CPA skips them (its
	// request-path default only resets state), so session bookkeeping items
	// replayed from another backend's execution never block the request.
	for _, tc := range []struct{ name, body string }{
		{"unsupported role", `{"input":[{"type":"message","role":"robot","content":"x"}]}`},
		{"unsupported part type", `{"input":[{"type":"message","role":"user","content":[{"type":"audio"}]}]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, eErr := BuildRequest("m", "openai-response", []byte(tc.body), nil)
			if eErr == nil || eErr.Class != errclass.ClassUnsupported {
				t.Fatalf("want ClassUnsupported, got %+v", eErr)
			}
		})
	}
	// Builtin execution-record types (Codex shell, image generation) and
	// arbitrary unknown types skip instead of rejecting — CPA parity that
	// holds in every compatibility mode.
	for _, tc := range []struct {
		name, typ string
		extra     string
	}{
		{"local shell call", "local_shell_call", `,"action":{"command":"ls"}`},
		{"image generation call", "image_generation_call", `,"result":"data:image/png;base64,AAA"`},
		{"unknown type", "brand_new_future_type", ``},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := `{"input":[{"type":"message","role":"user","content":"hi"},{"type":"` + tc.typ + `"` + tc.extra + `},{"type":"message","role":"user","content":"bye"}]}`
			m := mustBuild(t, "openai-response", body, nil)
			msgs := m["messages"].([]any)
			if len(msgs) != 2 {
				t.Fatalf("item type %q not skipped: %d messages", tc.typ, len(msgs))
			}
		})
	}
	// Strict mode keeps the same replay leniency.
	out, eErr := BuildRequest("m", "openai-response", []byte(`{"input":[{"type":"local_shell_call","action":{}}]}`), nil, "strict")
	if eErr != nil {
		t.Fatalf("strict mode unexpected error: %+v", eErr)
	}
	// The skipped-only history is empty after translation; the minItems
	// guard substitutes the placeholder user turn (upstream 400s on
	// "messages": []), same as the non-strict path.
	assertPlaceholderUserTurn(t, decodeOut(t, out, eErr))
	// A non-function tool type is unsupported_protocol_or_parameter (FR-009).
	_, eErr = BuildRequest("m", "openai-response", []byte(`{"tools":[{"type":"web_search"}]}`), nil, "strict")
	if eErr == nil || eErr.Class != errclass.ClassUnsupported {
		t.Fatalf("unsupported tool type: want ClassUnsupported, got %+v", eErr)
	}
}

func TestResponsesReasoningEffortValidated(t *testing.T) {
	// Undeclared capability (nil ts): CommandCode's /models carries no
	// thinking metadata, so the client's effort is forwarded verbatim and
	// the upstream decides — xhigh/max included.
	out := mustBuild(t, "openai-response", `{"reasoning":{"effort":"xhigh"},"input":"hi"}`, nil)
	if out["reasoning_effort"] != "xhigh" {
		t.Fatalf("undeclared xhigh = %v", out["reasoning_effort"])
	}
	out = mustBuild(t, "openai-response", `{"reasoning":{"effort":"high"},"input":"hi"}`, nil)
	if out["reasoning_effort"] != "high" {
		t.Fatalf("supported effort = %v", out["reasoning_effort"])
	}

	// A declared capability opts back into eager validation: a level outside
	// the declaration is rejected naming the raw value, a declared one is
	// forwarded normalized.
	_, eErr := BuildRequest("m", "openai-response",
		[]byte(`{"reasoning":{"effort":"xhigh"},"input":"hi"}`),
		&pluginapi.ThinkingSupport{Levels: []string{"low", "medium"}})
	if eErr == nil || eErr.Class != errclass.ClassUnsupported ||
		!strings.Contains(eErr.Message, `"xhigh"`) {
		t.Fatalf("declared-unsupported effort err = %+v", eErr)
	}
	ts := &pluginapi.ThinkingSupport{Levels: []string{"low", "medium", "high", "xhigh"}}
	out = mustBuild(t, "openai-response", `{"reasoning":{"effort":"XHigh"},"input":"hi"}`, ts)
	if out["reasoning_effort"] != "xhigh" {
		t.Fatalf("capability-aware effort = %v", out["reasoning_effort"])
	}
}

// F-drift pins: tool_choice preserved on both CC-target cross-format legs.
func TestClaudeSourceToolChoicePreserved(t *testing.T) {
	m := mustBuild(t, "claude",
		`{"tool_choice":{"type":"auto","name":""},"messages":[{"role":"user","content":"hi"}]}`, nil)
	if m["tool_choice"] != "auto" {
		t.Fatalf("auto tool_choice = %v", m["tool_choice"])
	}
	m = mustBuild(t, "claude",
		`{"tool_choice":{"type":"tool","name":"lookup"},"messages":[{"role":"user","content":"hi"}]}`, nil)
	tc, ok := m["tool_choice"].(map[string]any)
	if !ok || tc["type"] != "function" ||
		tc["function"].(map[string]any)["name"] != "lookup" {
		t.Fatalf("named tool_choice = %v", m["tool_choice"])
	}
	m = mustBuild(t, "claude",
		`{"tool_choice":{"type":"any"},"messages":[]}`, nil)
	if m["tool_choice"] != "required" {
		t.Fatalf("any tool_choice = %v", m["tool_choice"])
	}
}

func TestResponsesSourceToolChoicePreserved(t *testing.T) {
	m := mustBuild(t, "openai-response",
		`{"tool_choice":"auto","input":"hi"}`, nil)
	if m["tool_choice"] != "auto" {
		t.Fatalf("auto tool_choice = %v", m["tool_choice"])
	}
	m = mustBuild(t, "openai-response",
		`{"tool_choice":{"type":"function","name":"lookup"},"input":"hi"}`, nil)
	tc, ok := m["tool_choice"].(map[string]any)
	if !ok || tc["type"] != "function" ||
		tc["function"].(map[string]any)["name"] != "lookup" {
		t.Fatalf("named tool_choice = %v", m["tool_choice"])
	}
}

// tool_choice "none" is natively representable on CC-target legs and is
// preserved instead of rejected (FR-005).

func TestClaudeSourceNoneToolChoicePreserved(t *testing.T) {
	m := mustBuild(t, "claude",
		`{"tool_choice":{"type":"none","name":""},"messages":[]}`, nil)
	if m["tool_choice"] != "none" {
		t.Fatalf("none tool_choice = %v", m["tool_choice"])
	}
}

func TestResponsesSourceNoneToolChoicePreserved(t *testing.T) {
	m := mustBuild(t, "openai-response",
		`{"tool_choice":"none","input":"hi"}`, nil)
	if m["tool_choice"] != "none" {
		t.Fatalf("none tool_choice = %v", m["tool_choice"])
	}
}

// applyToolChoiceCC maps every normalized kind onto the CC wire format.

func TestApplyToolChoiceCC(t *testing.T) {
	cases := []struct {
		kind, name string
		want       any // nil asserts the field stays absent
	}{
		{shared.ToolChoiceAbsent, "", nil},
		{shared.ToolChoiceAuto, "", "auto"},
		{shared.ToolChoiceAny, "", "required"},
		{shared.ToolChoiceNone, "", "none"},
	}
	for _, tc := range cases {
		req := &ccRequest{}
		applyToolChoiceCC(req, tc.kind, tc.name)
		b, _ := json.Marshal(req)
		var m map[string]any
		if err := json.Unmarshal(b, &m); err != nil {
			t.Fatalf("%s: %v", tc.kind, err)
		}
		got, ok := m["tool_choice"]
		if got != tc.want || ok != (tc.want != nil) {
			t.Fatalf("%s: tool_choice = %v (present=%t), want %v", tc.kind, got, ok, tc.want)
		}
	}

	req := &ccRequest{}
	applyToolChoiceCC(req, shared.ToolChoiceNamed, "lookup")
	var named struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(req.ToolChoice, &named); err != nil ||
		named.Type != "function" || named.Function.Name != "lookup" {
		t.Fatalf("named tool_choice = %s", req.ToolChoice)
	}
}

// Exhaustiveness guard: applyToolChoiceCC is infallible because
// shared.DecodeToolChoice emits a closed set. Every kind in
// shared.AllToolChoiceKinds except absent must render a wire value; a new
// kind added to the slice without extending the renderer falls through to
// nothing and fails here.
func TestApplyToolChoiceCCKindsExhaustive(t *testing.T) {
	for _, kind := range shared.AllToolChoiceKinds {
		req := &ccRequest{}
		applyToolChoiceCC(req, kind, "probe")
		if kind == shared.ToolChoiceAbsent {
			if req.ToolChoice != nil {
				t.Fatalf("%s: tool_choice = %s, want absent", kind, req.ToolChoice)
			}
			continue
		}
		if req.ToolChoice == nil {
			t.Fatalf("kind %q rendered no tool_choice; extend applyToolChoiceCC", kind)
		}
	}
}

// Malformed tool_choice fails translation on both CC-target legs instead
// of being silently dropped.
func TestMalformedToolChoiceRejected(t *testing.T) {
	for _, format := range []string{"claude", "openai-response"} {
		body := `{"tool_choice":42,"messages":[]}`
		if format == "openai-response" {
			body = `{"tool_choice":42,"input":"hi"}`
		}
		compat := []string(nil)
		if format == "openai-response" {
			compat = []string{"strict"}
		}
		_, eErr := BuildRequest("m", format, []byte(body), nil, compat...)
		if eErr == nil || !strings.Contains(eErr.Message, "malformed tool_choice") {
			t.Fatalf("%s: err = %+v", format, eErr)
		}
	}
}

// buildOpenAIRequest injects stream_options.include_usage when the client
// streams without it (usage-capture parity with responsesToChat) and
// preserves an explicit client stream_options untouched. Non-streaming
// requests are never modified.
func TestOpenAISourceStreamOptionsUsageInjection(t *testing.T) {
	out, eErr := BuildRequest("m", "openai", []byte(`{"model":"m","messages":[],"stream":true}`), nil)
	if eErr != nil {
		t.Fatalf("BuildRequest: %+v", eErr)
	}
	if !strings.Contains(string(out), `"include_usage":true`) {
		t.Fatalf("streaming openai request missing injected stream_options: %s", out)
	}
	out, eErr = BuildRequest("m", "openai", []byte(`{"model":"m","messages":[],"stream":true,"stream_options":{"include_usage":false}}`), nil)
	if eErr != nil {
		t.Fatalf("BuildRequest explicit: %+v", eErr)
	}
	if !strings.Contains(string(out), `"include_usage":false`) {
		t.Fatalf("explicit client stream_options was not preserved: %s", out)
	}
	out, eErr = BuildRequest("m", "openai", []byte(`{"model":"m","messages":[]}`), nil)
	if eErr != nil {
		t.Fatalf("BuildRequest non-stream: %+v", eErr)
	}
	if strings.Contains(string(out), "stream_options") {
		t.Fatalf("non-streaming openai request must not carry stream_options: %s", out)
	}
}

// claudeToChat injects the usage trailer only for streaming requests.
func TestClaudeSourceStreamOptionsUsageInjection(t *testing.T) {
	out, eErr := BuildRequest("m", "claude", []byte(`{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"stream":true}`), nil)
	if eErr != nil {
		t.Fatalf("BuildRequest: %+v", eErr)
	}
	if !strings.Contains(string(out), `"include_usage":true`) {
		t.Fatalf("streaming claude request missing stream_options: %s", out)
	}
	out, eErr = BuildRequest("m", "claude", []byte(`{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`), nil)
	if eErr != nil {
		t.Fatalf("BuildRequest non-stream: %+v", eErr)
	}
	if strings.Contains(string(out), "stream_options") {
		t.Fatalf("non-streaming claude request must not carry stream_options: %s", out)
	}
}

// Tool-result images are relocated, not rejected: the text stays on the
// tool message and the image moves into a following user message signed
// with shared.ToolResultImageNote (the pass-through philosophy of the
// cross-protocol translators, adapted to CC's text-only tool field).
func TestFromResponsesToolImageRelocated(t *testing.T) {
	out, eErr := BuildRequest("m", "openai-response", []byte(`{"input":[
		{"type":"message","role":"user","content":"hi"},
		{"type":"function_call","call_id":"c1","name":"snap","arguments":"{}"},
		{"type":"function_call_output","call_id":"c1","output":[
			{"type":"text","text":"shot"},
			{"type":"input_image","image_url":"https://x/i.png"}]}]}`), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	msgs := decodeOut(t, out, nil)["messages"].([]any)
	var toolMsg, userMsg map[string]any
	var toolIndex int
	for i, raw := range msgs {
		m := raw.(map[string]any)
		switch m["role"] {
		case "tool":
			toolMsg = m
			toolIndex = i
		case "user":
			if userMsg == nil && i == toolIndex+1 {
				userMsg = m
			}
		}
	}
	if toolMsg == nil || toolMsg["content"] != "shot" {
		t.Fatalf("tool message = %v, want content \"shot\"", toolMsg)
	}
	if userMsg == nil {
		t.Fatal("relocated user message missing")
	}
	parts := userMsg["content"].([]any)
	note := parts[0].(map[string]any)
	if note["type"] != "text" || note["text"] != shared.ToolResultImageNote {
		t.Fatalf("note part = %v", note)
	}
	img := parts[1].(map[string]any)
	if img["type"] != "image_url" || img["image_url"].(map[string]any)["url"] != "https://x/i.png" {
		t.Fatalf("image part = %v", img)
	}
}

// Claude-source tool_result images get the same relocation on the CC route.
func TestFromClaudeToolImageRelocated(t *testing.T) {
	out, eErr := BuildRequest("m", "claude", []byte(`{"max_tokens":10,"messages":[
		{"role":"user","content":"hi"},
		{"role":"assistant","content":[{"type":"tool_use","id":"t","name":"snap","input":{}}]},
		{"role":"user","content":[
			{"type":"tool_result","tool_use_id":"t","content":[
				{"type":"text","text":"shot"},
				{"type":"image","source":{"type":"url","url":"https://x/i.png"}}]}]}]}`), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	msgs := decodeOut(t, out, nil)["messages"].([]any)
	var toolMsg, userMsg map[string]any
	var toolIndex int
	for i, raw := range msgs {
		m := raw.(map[string]any)
		switch m["role"] {
		case "tool":
			if m["tool_call_id"] == "t" {
				toolMsg = m
				toolIndex = i
			}
		case "user":
			if userMsg == nil && i == toolIndex+1 {
				userMsg = m
			}
		}
	}
	if toolMsg == nil || toolMsg["content"] != "shot" {
		t.Fatalf("tool message = %v, want content \"shot\"", toolMsg)
	}
	if userMsg == nil {
		t.Fatal("relocated user message missing")
	}
	parts := userMsg["content"].([]any)
	note := parts[0].(map[string]any)
	if note["type"] != "text" || note["text"] != shared.ToolResultImageNote {
		t.Fatalf("note part = %v", note)
	}
	img := parts[1].(map[string]any)
	if img["type"] != "image_url" || img["image_url"].(map[string]any)["url"] != "https://x/i.png" {
		t.Fatalf("image part = %v", img)
	}
}

// Tool calls referencing declarations the request does not carry are
// passed through upstream instead of rejected (CPA parity: canonicalName's
// terminal fallback in responses_tool_index.go never fails). Clients that
// prune the tool list while replaying history keep working; upstream
// decides whether it recognizes the name.
func TestResponsesUndeclaredToolCallsPassthrough(t *testing.T) {
	// Namespaced call with no matching declaration.
	m := mustBuild(t, "openai-response",
		`{"input":[{"type":"function_call","call_id":"c1","namespace":"fs","name":"patch","arguments":"{}"}]}`, nil)
	calls := m["messages"].([]any)[0].(map[string]any)["tool_calls"].([]any)
	call := calls[0].(map[string]any)["function"].(map[string]any)
	if call["name"] != "fs__patch" {
		t.Fatalf("namespaced passthrough name = %v", call["name"])
	}

	// Bare name that two namespaces both declare: ambiguous, pass through.
	m = mustBuild(t, "openai-response",
		`{"tools":[{"type":"namespace","name":"a","tools":[{"type":"function","name":"same","parameters":{"type":"object"}}]},
		  {"type":"namespace","name":"b","tools":[{"type":"function","name":"same","parameters":{"type":"object"}}]}],
		 "input":[{"type":"function_call","call_id":"c1","name":"same","arguments":"{}"}]}`, nil)
	amb := m["messages"].([]any)[0].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)["function"].(map[string]any)
	if amb["name"] != "same" {
		t.Fatalf("ambiguous bare passthrough name = %v", amb["name"])
	}

	// Undeclared custom call: emitted as a function call with the freeform
	// {"input": string} transport (CPA wraps it likewise).
	m = mustBuild(t, "openai-response",
		`{"input":[{"type":"custom_tool_call","call_id":"c1","name":"exec","input":"text(1);"}]}`, nil)
	cust := m["messages"].([]any)[0].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)["function"].(map[string]any)
	if cust["name"] != "exec" || cust["arguments"] != `{"input":"text(1);"}` {
		t.Fatalf("custom passthrough = %v", cust)
	}
}

// Parallel tool results with images: the carrier must not split the
// contiguous run of tool messages (a strict CC wire rejects tool messages
// separated by user turns). One carrier message is emitted after the run.
func TestResponsesParallelToolImageCarriersContiguous(t *testing.T) {
	m := mustBuild(t, "openai-response", `{"input":[
		{"type":"function_call","call_id":"c1","name":"snap","arguments":"{}"},
		{"type":"function_call","call_id":"c2","name":"snap","arguments":"{}"},
		{"type":"function_call_output","call_id":"c1","output":[
			{"type":"text","text":"a"},{"type":"input_image","image_url":"https://x/1.png"}]},
		{"type":"function_call_output","call_id":"c2","output":[
			{"type":"text","text":"b"},{"type":"input_image","image_url":"https://x/2.png"}]}]}`, nil)
	msgs := m["messages"].([]any)
	// assistant(tool_calls c1,c2) -> tool(c1) -> tool(c2) -> user[carrier]
	if len(msgs) != 4 {
		t.Fatalf("want 4 messages, got %d: %v", len(msgs), msgs)
	}
	asst := msgs[0].(map[string]any)
	if asst["role"] != "assistant" || len(asst["tool_calls"].([]any)) != 2 {
		t.Fatalf("assistant turn wrong: %v", asst)
	}
	for i, want := range []string{"c1", "c2"} {
		if msgs[i+1].(map[string]any)["role"] != "tool" {
			t.Fatalf("message %d not tool: %v", i+1, msgs[i+1])
		}
		if msgs[i+1].(map[string]any)["tool_call_id"] != want {
			t.Fatalf("message %d id = %v, want %s", i+1, msgs[i+1].(map[string]any)["tool_call_id"], want)
		}
	}
	carrier := msgs[3].(map[string]any)
	if carrier["role"] != "user" {
		t.Fatalf("carrier missing: %v", carrier)
	}
	parts := carrier["content"].([]any)
	if parts[0].(map[string]any)["text"] != shared.ToolResultImageNote ||
		parts[1].(map[string]any)["image_url"].(map[string]any)["url"] != "https://x/1.png" ||
		parts[2].(map[string]any)["image_url"].(map[string]any)["url"] != "https://x/2.png" {
		t.Fatalf("carrier parts wrong: %v", parts)
	}
}

// Claude-source twin: two tool_result blocks in one turn keep their tool
// messages contiguity; the carrier lands after the last tool message.
func TestClaudeParallelToolImageCarriersContiguous(t *testing.T) {
	out, eErr := BuildRequest("m", "claude", []byte(`{"max_tokens":10,"messages":[
		{"role":"user","content":"hi"},
		{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"snap","input":{}},{"type":"tool_use","id":"t2","name":"snap","input":{}}]},
		{"role":"user","content":[
			{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"a"},{"type":"image","source":{"type":"url","url":"https://x/1.png"}}]},
			{"type":"tool_result","tool_use_id":"t2","content":[{"type":"text","text":"b"},{"type":"image","source":{"type":"url","url":"https://x/2.png"}}]}]}]}`), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	msgs := decodeOut(t, out, nil)["messages"].([]any)
	if len(msgs) != 5 {
		t.Fatalf("want 5 messages, got %d: %v", len(msgs), msgs)
	}
	for i, want := range []string{"t1", "t2"} {
		msg := msgs[i+2].(map[string]any)
		if msg["role"] != "tool" || msg["tool_call_id"] != want {
			t.Fatalf("tool run broken at %d: %v", i+1, msg)
		}
	}
	parts := msgs[4].(map[string]any)["content"].([]any)
	if parts[0].(map[string]any)["text"] != shared.ToolResultImageNote ||
		parts[1].(map[string]any)["image_url"].(map[string]any)["url"] != "https://x/1.png" ||
		parts[2].(map[string]any)["image_url"].(map[string]any)["url"] != "https://x/2.png" {
		t.Fatalf("carrier parts wrong: %v", parts)
	}
}

// A bare object input carries item identity through the responses leg:
// one user message, no rejection (kernel normalizes the object).
func TestResponsesBareObjectInput(t *testing.T) {
	m := mustBuild(t, "openai-response", `{"input":{"type":"message","role":"user","content":"hi"}}`, nil)
	msgs := m["messages"].([]any)
	if len(msgs) != 1 || msgs[0].(map[string]any)["role"] != "user" || msgs[0].(map[string]any)["content"] != "hi" {
		t.Fatalf("bare object input = %v", msgs)
	}
}

// Object-shaped function-call arguments pass through to the CC wire as
// their canonical JSON text (CPA gjson parity): the decode no longer
// rejects a stacking client that forgot to stringify its arguments.
func TestResponsesObjectArgumentsPassThrough(t *testing.T) {
	m := mustBuild(t, "openai-response", `{"input":[
		{"type":"function_call","call_id":"c1","name":"f","arguments":{"x":1,"nested":{"k":true}}},
		{"type":"custom_tool_call","call_id":"c2","name":"exec","input":{"cmd":"ls"}},
		{"type":"function_call_output","call_id":"c1","output":"ok"}]}`, nil)
	msgs := m["messages"].([]any)
	asst := msgs[0].(map[string]any)
	calls := asst["tool_calls"].([]any)
	first := calls[0].(map[string]any)["function"].(map[string]any)
	if first["arguments"] != `{"x":1,"nested":{"k":true}}` {
		t.Errorf("object arguments = %v, want canonical JSON text", first["arguments"])
	}
	outputTurn := msgs[1].(map[string]any)
	if outputTurn["role"] != "tool" || outputTurn["tool_call_id"] != "c1" {
		t.Fatalf("tool turn wrong: %v", outputTurn)
	}
}
