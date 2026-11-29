package chatcompletions

import (
	"bytes"
	"encoding/json"

	"ollama-cliproxyapi/internal/errclass"
)

// toolSchemaSizeLimit is the per-tool hard maximum on the serialized
// function.parameters schema observed on size-limited local server backends
// behind Ollama: oversized schemas are rejected with a 400 validation error
// ("schema exceeds maximum allowed size"-flavored diagnostics). The limit is
// undocumented; 8192 bytes is the size the upstream client ecosystem
// converged on as safe (the observed failures only involve schemas
// comfortably past it).
const toolSchemaSizeLimit = 8192

// slimToolSchemas ensures every tool's serialized parameters schema in a
// CC body fits the upstream size limit, slimming only the oversized ones:
// stage one compacts whitespace, stage two strips dispensable metadata
// (default/examples/title/$schema/$id/$comment) at every level, stage
// three strips nested descriptions, and stage four drops the root
// description. The pass stops as soon as the schema fits — minimal
// intervention — and structure (properties/required/enums/constraints) is
// never touched, because a truncated schema silently changes the tool
// contract. Schemas under the limit (and bodies without tools at all)
// pass through byte-identical: no parse, no rewrite. A schema that stays
// oversized after stage four (pathological structure-only bulk) is sent
// slimmest rather than dropped; the upstream remains the authority there.
//
// The check also looks for "input_schema" so the pass runs after the
// Claude translation leg as well; only the final CC shapes' tools are
// ever rewritten.
func slimToolSchemas(body []byte) ([]byte, *errclass.Error) {
	if !bytes.Contains(body, []byte(`"parameters"`)) &&
		!bytes.Contains(body, []byte(`"input_schema"`)) {
		return body, nil
	}
	var req map[string]json.RawMessage
	if err := json.Unmarshal(body, &req); err != nil {
		// The body already decoded successfully at its emission point;
		// never fail the request over the size pass.
		return body, nil
	}
	toolsRaw, ok := req["tools"]
	if !ok {
		return body, nil
	}
	var tools []map[string]json.RawMessage
	if err := json.Unmarshal(toolsRaw, &tools); err != nil {
		return body, nil
	}
	toolsChanged := false
	for i, tool := range tools {
		var fn map[string]json.RawMessage
		if json.Unmarshal(tool["function"], &fn) != nil {
			continue
		}
		params, ok := fn["parameters"]
		if !ok || len(params) <= toolSchemaSizeLimit {
			continue
		}
		slimmed, okSlim := slimJSONSchema(params)
		if !okSlim || len(slimmed) >= len(params) {
			continue
		}
		fn["parameters"] = slimmed
		fixed, err := json.Marshal(fn)
		if err != nil {
			continue
		}
		tool["function"] = fixed
		tools[i] = tool
		toolsChanged = true
	}
	if !toolsChanged {
		return body, nil
	}
	fixedTools, err := json.Marshal(tools)
	if err != nil {
		return body, nil
	}
	req["tools"] = fixedTools
	out, err := json.Marshal(req)
	if err != nil {
		return body, nil
	}
	return out, nil
}

// slimJSONSchema runs the slimming stages over one decoded schema node and
// returns the serialized result; okSlim is false when the value cannot be
// walked (non-object/array roots pass through compacted at most).
func slimJSONSchema(raw json.RawMessage) (json.RawMessage, bool) {
	var node any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&node); err != nil {
		return raw, false
	}
	if measureJSONNode(node) <= toolSchemaSizeLimit {
		// Whitespace-bloat only: compaction alone already fits. The
		// original raw (already compact or not) is returned only if the
		// node cannot be re-marshaled.
		return marshalSlimmedOrRaw(node, raw), true
	}
	// Stage two: dispensable metadata at every level.
	stripSchemaMetadata(node)
	if measureJSONNode(node) <= toolSchemaSizeLimit {
		return marshalSlimmedOrRaw(node, raw), true
	}
	// Stage three: nested descriptions (the bulk carrier); the root
	// description survives this stage.
	for _, child := range schemaChildren(node) {
		stripNestedDescriptions(child)
	}
	if measureJSONNode(node) <= toolSchemaSizeLimit {
		return marshalSlimmedOrRaw(node, raw), true
	}
	// Stage four: the root description goes only when nothing else fit.
	if root, ok := node.(map[string]any); ok {
		delete(root, "description")
	}
	return marshalSlimmedOrRaw(node, raw), true
}

// marshalSlimmedOrRaw serializes a slimmed node into compact JSON, falling
// back to the original bytes when the node cannot be represented.
func marshalSlimmedOrRaw(node any, raw json.RawMessage) json.RawMessage {
	out, err := json.Marshal(node)
	if err != nil {
		return raw
	}
	return json.RawMessage(compactJSONBytes(out))
}

// schemaChildren lists the direct child nodes of a schema node: the values
// of an object or the elements of an array. Used to keep root-level keys
// (notably the root description) out of the nested-stripping walk.
func schemaChildren(node any) []any {
	switch v := node.(type) {
	case map[string]any:
		out := make([]any, 0, len(v))
		for _, child := range v {
			out = append(out, child)
		}
		return out
	case []any:
		return v
	}
	return nil
}

// measureJSONNode sizes a node the way the upstream validator consumes the
// schema: its serialized form.
func measureJSONNode(node any) int {
	out, nilErr := json.Marshal(node)
	if nilErr != nil {
		return 0
	}
	return len(compactJSONBytes(out))
}

// compactJSONBytes removes insignificant JSON whitespace from a valid
// single-value document; on any failure the input is returned unchanged.
func compactJSONBytes(in []byte) []byte {
	var buf bytes.Buffer
	if json.Compact(&buf, in) != nil {
		return in
	}
	return buf.Bytes()
}

// stripSchemaMetadata removes keys that carry no validation semantics from
// every object level: client defaults, examples, titles, and $ref-adjacent
// document metadata the flavor ignores.
func stripSchemaMetadata(node any) {
	switch v := node.(type) {
	case map[string]any:
		for _, key := range []string{"default", "examples", "title", "$schema", "$id", "$comment"} {
			delete(v, key)
		}
		for _, child := range v {
			stripSchemaMetadata(child)
		}
	case []any:
		for _, child := range v {
			stripSchemaMetadata(child)
		}
	}
}

// stripNestedDescriptions removes description keys from every object level
// except the root node itself; root and function-level descriptions are
// what the model reads first, so they go last (slimJSONSchema handles the
// root by never passing it here — nested walk starts at children).
func stripNestedDescriptions(node any) {
	switch v := node.(type) {
	case map[string]any:
		for key, child := range v {
			if key == "description" {
				delete(v, key)
				continue
			}
			stripNestedDescriptions(child)
		}
	case []any:
		for _, child := range v {
			stripNestedDescriptions(child)
		}
	}
}
