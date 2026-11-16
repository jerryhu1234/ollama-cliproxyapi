package shared

import (
	"bytes"
	"encoding/json"
	"strings"
	"sync"
	"testing"
)

func TestBuildResponsesToolContextNamespaceAdditionalStrict(t *testing.T) {
	strict := true
	req := &ResponsesRequest{
		Tools: []RespTool{{Type: "namespace", Name: "fs", Tools: []RespTool{{Type: "custom", Name: "patch", Format: json.RawMessage(`{"type":"text"}`)}}}},
		Input: json.RawMessage(`[{"type":"additional_tools","tools":[{"type":"function","name":"sum","strict":true,"parameters":{"type":"object","properties":{"n":{"const":900719925474099312345}}}}]}]`),
	}
	ctx, tools, e := BuildResponsesToolContext(req, "chat")
	if e != nil || len(tools) != 2 {
		t.Fatalf("tools=%#v err=%v", tools, e)
	}
	if id, e := ctx.ResolveCall("fs", "patch"); e != nil || id.ChatName != "fs__patch" || id.Kind != "custom" {
		t.Fatalf("namespace identity=%#v err=%v", id, e)
	}
	if id, ok := ctx.ResolveChatName("sum"); !ok || id.Kind != "function" {
		t.Fatalf("reverse=%#v %v", id, ok)
	}
	if tools[1].Function.Strict == nil || *tools[1].Function.Strict != strict || !bytes.Contains(tools[1].Function.Parameters, []byte("900719925474099312345")) {
		t.Fatalf("strict/schema lost: %#v", tools[1])
	}
}

func TestBuildResponsesToolContextRejectsAmbiguityCollisionAndUnsupported(t *testing.T) {
	for name, req := range map[string]*ResponsesRequest{
		"collision": {Tools: []RespTool{{Type: "function", Name: "a__b"}, {Type: "namespace", Name: "a", Tools: []RespTool{{Type: "function", Name: "b"}}}}},
		"nested":    {Tools: []RespTool{{Type: "namespace", Name: "a", Tools: []RespTool{{Type: "namespace", Name: "b"}}}}},
		"builtin":   {Tools: []RespTool{{Type: "web_search", Name: "web"}}},
		"long":      {Tools: []RespTool{{Type: "namespace", Name: strings.Repeat("n", 63), Tools: []RespTool{{Type: "function", Name: "xx"}}}}},
	} {
		t.Run(name, func(t *testing.T) {
			if _, _, e := BuildResponsesToolContext(req, "chat"); e == nil {
				t.Fatal("expected rejection")
			}
		})
	}
	req := &ResponsesRequest{Tools: []RespTool{{Type: "namespace", Name: "a", Tools: []RespTool{{Type: "function", Name: "same"}}}, {Type: "namespace", Name: "b", Tools: []RespTool{{Type: "custom", Name: "same"}}}}}
	ctx, _, e := BuildResponsesToolContext(req, "chat")
	if e != nil {
		t.Fatal(e)
	}
	if _, e = ctx.ResolveCall("", "same"); e == nil {
		t.Fatal("ambiguous bare local accepted")
	}
}

func TestBuildResponsesToolContextRejectsDuplicateIdentityWithDifferentKind(t *testing.T) {
	function := RespTool{Type: "function", Name: "same", Description: "d", Strict: boolPtr(true), Parameters: json.RawMessage(`{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}`)}
	custom := RespTool{Type: "custom", Name: "same", Description: "d", Strict: boolPtr(true)}
	for _, tools := range [][]RespTool{{function, custom}, {custom, function}} {
		req := &ResponsesRequest{Tools: []RespTool{{Type: "namespace", Name: "n", Tools: tools}}}
		if _, _, e := BuildResponsesToolContext(req, "chat"); e == nil || e.StatusCode != 400 {
			t.Fatalf("different kinds merged for order %#v: %v", tools, e)
		}
	}
}

func boolPtr(v bool) *bool { return &v }

// TestResolveCallPassthrough asserts the CPA-parity tool-call name ladder:
// a call referencing a missing declaration never fails, it passes the name
// through upstream (canonicalName's terminal fallback in
// responses_tool_index.go). Declared identities still win their chat name;
// namespace passthrough keeps this repo's ns__name convention. The
// alias-avoid ladder step is unreachable here because build-time collision
// rejection already guarantees a passthrough candidate cannot equal a
// declared chat name.
func TestResolveCallPassthrough(t *testing.T) {
	req := &ResponsesRequest{Tools: []RespTool{
		{Type: "namespace", Name: "a", Tools: []RespTool{{Type: "function", Name: "same"}}},
		{Type: "namespace", Name: "b", Tools: []RespTool{{Type: "function", Name: "same"}}},
		{Type: "function", Name: "flat"},
	}}
	ctx, _, e := BuildResponsesToolContext(req, "chat")
	if e != nil {
		t.Fatal(e)
	}
	if got := ctx.ResolveCallPassthrough("", "flat"); got != "flat" {
		t.Errorf("declared flat = %q, want flat", got)
	}
	if got := ctx.ResolveCallPassthrough("a", "same"); got != "a__same" {
		t.Errorf("declared namespaced = %q, want a__same", got)
	}
	if got := ctx.ResolveCallPassthrough("", "same"); got != "same" {
		t.Errorf("ambiguous bare = %q, want the bare name", got)
	}
	if got := ctx.ResolveCallPassthrough("z", "undeclared"); got != "z__undeclared" {
		t.Errorf("undeclared namespace = %q, want z__undeclared", got)
	}
	empty := emptyResponsesToolContext()
	if got := empty.ResolveCallPassthrough("ns", "n"); got != "ns__n" {
		t.Errorf("empty context = %q, want ns__n", got)
	}

	// A namespaced call whose qualified passthrough candidate equals a
	// *declared* flat tool name must not alias onto that other tool's
	// identity (CPA's avoidAlias guard at the call site).
	req2 := &ResponsesRequest{Tools: []RespTool{
		{Type: "function", Name: "z__undeclared", Parameters: json.RawMessage(`{"type":"object"}`)},
	}}
	ctx2, _, e := BuildResponsesToolContext(req2, "chat")
	if e != nil {
		t.Fatal(e)
	}
	if got := ctx2.ResolveCallPassthrough("z", "undeclared"); got != "z__undeclared_1" {
		t.Errorf("alias guard = %q, want z__undeclared_1", got)
	}
}

// A bare object with no type but a content field carries item identity via
// the compact-item default, matching the array form {"content":"hi"}.
func TestDecodeInputItemsObjectContentOnly(t *testing.T) {
	var req ResponsesRequest
	if err := json.Unmarshal([]byte(`{"input":{"content":"hi"}}`), &req); err != nil {
		t.Fatal(err)
	}
	items, eErr := req.DecodeInputItems()
	if eErr != nil || len(items) != 1 || items[0].Type != "message" || string(items[0].Content) != `"hi"` {
		t.Errorf("content-only object = %+v, %v", items, eErr)
	}
}

func TestResponsesFormatRoundTripPreservesRawSchema(t *testing.T) {
	raw := json.RawMessage(`{"type":"json_schema","name":"n","description":"d","strict":false,"schema":{"type":"object","properties":{"n":{"const":900719925474099312345}}}}`)
	chat, e := ResponsesTextFormatToChat(raw)
	if e != nil {
		t.Fatal(e)
	}
	back, e := ChatResponseFormatToResponses(chat)
	if e != nil {
		t.Fatal(e)
	}
	if !bytes.Contains(chat, []byte("900719925474099312345")) || !bytes.Contains(back, []byte("900719925474099312345")) || !bytes.Contains(back, []byte(`"strict":false`)) {
		t.Fatalf("roundtrip lost fields: %s %s", chat, back)
	}
	for _, bad := range []json.RawMessage{json.RawMessage(`{"type":"unknown"}`), json.RawMessage(`{"type":"json_schema","schema":{}}`)} {
		if _, e := ResponsesTextFormatToChat(bad); e == nil {
			t.Fatalf("accepted %s", bad)
		}
	}
}

func TestValidateResponsesChatOptionsMatrixAndRedaction(t *testing.T) {
	allowed := `{"metadata":{},"store":false,"background":null,"service_tier":"default","truncation":"disabled","prompt_cache_key":"k","prompt_cache_retention":"24h","user":"u","safety_identifier":"s","include":[],"unknown_future":{"x":1}}`
	if e := ValidateResponsesChatOptions([]byte(allowed)); e != nil {
		t.Fatal(e)
	}
	for _, bad := range []string{
		`{"store":true}`, `{"background":true}`, `{"previous_response_id":"secret-id"}`, `{"conversation":"secret-conv"}`, `{"include":["secret"]}`, `{"max_tool_calls":2}`, `{"truncation":"auto"}`, `{"service_tier":"priority"}`, `{"metadata":"bad"}`,
	} {
		e := ValidateResponsesChatOptions([]byte(bad))
		if e == nil {
			t.Fatalf("accepted %s", bad)
		}
		if strings.Contains(e.Message, "secret") {
			t.Fatalf("leaked value: %s", e.Message)
		}
	}
}

func TestResponsesToolContextRequestLocalConcurrency(t *testing.T) {
	custom := &ResponsesRequest{Tools: []RespTool{{Type: "custom", Name: "same"}}}
	function := &ResponsesRequest{Tools: []RespTool{{Type: "function", Name: "same"}}}
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			c, _, e := BuildResponsesToolContext(custom, "chat")
			if e != nil || !c.IsCustom("same") {
				t.Errorf("custom context %v %v", c, e)
			}
		}()
		go func() {
			defer wg.Done()
			c, _, e := BuildResponsesToolContext(function, "chat")
			if e != nil || c.IsCustom("same") {
				t.Errorf("function context %v %v", c, e)
			}
		}()
	}
	wg.Wait()
}
