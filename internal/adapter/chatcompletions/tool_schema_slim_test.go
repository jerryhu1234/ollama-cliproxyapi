package chatcompletions

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

// The upstream (Moonshot-flavored backends behind the Ollama gateway)
// enforces a hard maximum size on each tool's serialized
// tools[].function.parameters JSON schema and rejects oversized ones with
// 400 "tools.function.parameters is not a valid moonshot flavored json
// schema, details: <At path 'root': schema exceeds maximum allowed size>".
// Clients routinely ship schemas far past the limit (descriptions,
// defaults, examples carried from MCP/tool registries). Every CC-body
// emission point therefore slims oversized tool schemas at the boundary:
// whitespace compaction first, then dispensable metadata, then nested
// descriptions, then the root description — stopping as soon as the schema
// fits. Structure (properties, required, enums) is never touched, so the
// model still receives a valid schema. Schemas already under the limit
// keep the untouched fast path.

// fatSchemaJSON builds a serialized JSON-schema object whose serialized
// length comfortably exceeds the upstream limit: props property objects,
// each with a long nested description plus default/examples values.
func fatSchemaJSON(props int) string {
	var b strings.Builder
	fmt.Fprintf(&b, `{"type":"object","description":"root tool description that should survive slimming","required":["first"],"properties":{`)
	for i := 0; i < props; i++ {
		if i > 0 {
			b.WriteString(",")
		}
		fmt.Fprintf(&b, `"prop_%d":{"type":"string","description":"%s","default":"x","examples":["y"],"minLength":1}`,
			i, strings.Repeat("nested description padding ", 25))
	}
	b.WriteString(`}}`)
	return b.String()
}

func schemaSize(t *testing.T, body map[string]any, toolIdx int) (int, map[string]any) {
	t.Helper()
	tools, _ := body["tools"].([]any)
	if toolIdx >= len(tools) {
		t.Fatalf("tool %d missing", toolIdx)
	}
	fn := tools[toolIdx].(map[string]any)["function"].(map[string]any)
	params := fn["parameters"].(map[string]any)
	raw, err := json.Marshal(params)
	if err != nil {
		t.Fatalf("re-marshal parameters: %v", err)
	}
	return len(raw), params
}

func checkSlimmed(t *testing.T, out []byte) {
	t.Helper()
	body := decodeOut(t, out, nil)
	size, params := schemaSize(t, body, 0)
	if size > 8192 {
		t.Fatalf("parameters still %d bytes after slimming", size)
	}
	// Structure survives: properties, required, and the leaf shape.
	if _, ok := params["properties"]; !ok {
		t.Fatalf("properties lost: %v", params)
	}
	props := params["properties"].(map[string]any)
	if _, ok := props["prop_0"]; !ok {
		t.Fatalf("property names lost: %v", props)
	}
	req, _ := params["required"].([]any)
	if len(req) == 0 || req[0].(string) != "first" {
		t.Fatalf("required lost: %v", params["required"])
	}
	p0 := props["prop_0"].(map[string]any)
	if p0["type"] != "string" || p0["minLength"] != float64(1) {
		t.Fatalf("leaf structure lost: %v", p0)
	}
	// Nested descriptions and dispensable metadata are gone.
	if desc, ok := p0["description"].(string); ok && len(desc) > 0 {
		t.Fatalf("nested description survived stage two: %q", desc)
	}
	if _, ok := p0["default"]; ok {
		t.Fatalf("default survived slimming: %v", p0)
	}
	if _, ok := p0["examples"]; ok {
		t.Fatalf("examples survived slimming: %v", p0)
	}
	// The root description survives: nested bloat was enough to fit.
	if desc, ok := params["description"].(string); !ok || !strings.HasPrefix(desc, "root tool description") {
		t.Fatalf("root description should survive unless still oversized: %v", params["description"])
	}
}

func TestSlimOpenAIOversizedToolSchema(t *testing.T) {
	body := fmt.Sprintf(
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"do","description":"d","parameters":%s}}]}`,
		fatSchemaJSON(20))
	out, eErr := BuildRequest("m", "openai", []byte(body), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	checkSlimmed(t, out)
}

func TestSlimClaudeOversizedToolSchema(t *testing.T) {
	body := fmt.Sprintf(
		`{"model":"x","max_tokens":64,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"do","description":"d","input_schema":%s}]}`,
		fatSchemaJSON(20))
	out, eErr := BuildRequest("m", "claude", []byte(body), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	checkSlimmed(t, out)
}

func TestSlimResponsesOversizedToolSchema(t *testing.T) {
	body := fmt.Sprintf(
		`{"model":"x","input":[{"type":"message","role":"user","content":"hi"}],"tools":[{"type":"function","name":"do","description":"d","parameters":%s}]}`,
		fatSchemaJSON(20))
	out, eErr := BuildRequest("m", "openai-response", []byte(body), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	checkSlimmed(t, out)
}

func TestSlimWhitespaceBloatStopsEarly(t *testing.T) {
	// Pretty-printing alone can push a structurally small schema past the
	// limit; stage-one minification must be enough, and later stages must
	// not run (minimal intervention).
	schema := fatSchemaJSON(8)
	var b strings.Builder
	for _, c := range schema {
		if c == ',' {
			b.WriteString(",\n")
			b.WriteString(strings.Repeat(" ", 120))
		} else {
			b.WriteRune(c)
		}
	}
	body := fmt.Sprintf(
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"do","description":"d","parameters":%s}}]}`,
		b.String())
	out, eErr := BuildRequest("m", "openai", []byte(body), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	size, params := schemaSize(t, decodeOut(t, out, nil), 0)
	if size > 8192 {
		t.Fatalf("whitespace-bloated parameters still %d bytes", size)
	}
	// Early stop: nested descriptions survive because compaction alone fit.
	p0 := params["properties"].(map[string]any)["prop_0"].(map[string]any)
	if desc, ok := p0["description"].(string); !ok || !strings.HasPrefix(desc, "nested description") {
		t.Fatalf("compaction-only repair should keep nested descriptions: %v", p0)
	}
}

func TestSlimUnderLimitByteIdentical(t *testing.T) {
	// Schemas under the limit keep the byte-identical passthrough, even
	// with descriptions/defaults that slimming would strip when oversized.
	body := `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"do","description":"keep me","parameters":{"type":"object","description":"small","properties":{"a":{"type":"string","description":"a","default":"z"}},"required":["a"]}}}]}`
	out, eErr := BuildRequest("m", "openai", []byte(body), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	if string(out) != body {
		t.Fatalf("under-limit body must pass through unchanged, got: %s", string(out))
	}
}

func TestSlimStructureOnlyNeverDropsProperties(t *testing.T) {
	// A pathological schema whose bulk is pure structure has no metadata to
	// strip: the root description drops, but properties are never removed —
	// a truncated schema would silently change the tool contract. The
	// slimmest valid form is what an extreme case can expect.
	props := 600
	var b strings.Builder
	b.WriteString(`{"type":"object","description":"root","properties":{`)
	for i := 0; i < props; i++ {
		if i > 0 {
			b.WriteString(",")
		}
		fmt.Fprintf(&b, `"p%d":{"type":"string"}`, i)
	}
	b.WriteString(`}}`)
	body := fmt.Sprintf(
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"do","parameters":%s}}]}`,
		b.String())
	out, eErr := BuildRequest("m", "openai", []byte(body), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	got := decodeOut(t, out, nil)
	_, params := schemaSize(t, got, 0)
	if _, ok := params["description"]; ok {
		t.Fatalf("root description should drop when no metadata remains: %v", params["description"])
	}
	if len(params["properties"].(map[string]any)) != props {
		t.Fatalf("properties must never be dropped")
	}
}
