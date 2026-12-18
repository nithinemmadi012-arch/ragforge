import type { JsonSchemaProperty, ParamsSchema } from "../api/types";

/**
 * Renders a form for a component's parameters straight from the JSON schema
 * the backend publishes (pydantic `Params` model). New backend components get
 * a settings form with no frontend changes.
 */
export function ParamsForm({ schema, values, onChange, disabled }: {
  schema: ParamsSchema;
  values: Record<string, unknown>;
  onChange: (values: Record<string, unknown>) => void;
  disabled?: boolean;
}) {
  const entries = Object.entries(schema.properties ?? {});
  if (!entries.length) return <p className="text-xs text-slate-400">No parameters.</p>;

  const set = (key: string, value: unknown) => {
    const next = { ...values };
    if (value === undefined || value === "") delete next[key];
    else next[key] = value;
    onChange(next);
  };

  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
      {entries.map(([key, prop]) => (
        <Field key={key} name={key} prop={prop} value={values[key]} onChange={(v) => set(key, v)} disabled={disabled} />
      ))}
    </div>
  );
}

/** Resolve `anyOf: [{type: X}, {type: "null"}]` (Optional[X]) to X. */
function resolveType(prop: JsonSchemaProperty): string {
  if (prop.type) return prop.type;
  const nonNull = prop.anyOf?.find((p) => p.type && p.type !== "null");
  return nonNull?.type ?? "string";
}

function Field({ name, prop, value, onChange, disabled }: {
  name: string;
  prop: JsonSchemaProperty;
  value: unknown;
  onChange: (value: unknown) => void;
  disabled?: boolean;
}) {
  const type = resolveType(prop);
  const label = prop.title ?? name;
  const placeholder = prop.default === undefined || prop.default === null ? "" : String(prop.default);
  const help = prop.description;

  if (type === "boolean") {
    const checked = value === undefined ? Boolean(prop.default) : Boolean(value);
    return (
      <label className="flex items-start gap-2 pt-5 text-sm text-slate-700" title={help}>
        <input
          type="checkbox"
          className="mt-0.5 h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
          checked={checked}
          disabled={disabled}
          onChange={(e) => onChange(e.target.checked)}
        />
        <span>
          {label}
          {help && <span className="block text-xs text-slate-400">{help}</span>}
        </span>
      </label>
    );
  }

  if (prop.enum) {
    return (
      <div>
        <span className="label">{label}</span>
        <select className="input" value={String(value ?? prop.default ?? "")} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
          {prop.enum.map((opt) => (
            <option key={String(opt)} value={String(opt)}>{String(opt)}</option>
          ))}
        </select>
      </div>
    );
  }

  if (type === "array") {
    // list[str] or tuple[int, int]: edited as comma-separated values
    const itemType = prop.items?.type ?? prop.prefixItems?.[0]?.type ?? "string";
    const current = Array.isArray(value) ? value : Array.isArray(prop.default) ? prop.default : [];
    return (
      <div>
        <span className="label">{label}</span>
        <input
          className="input"
          defaultValue={current.join(", ")}
          disabled={disabled}
          title={help}
          onBlur={(e) => {
            const parts = e.target.value.split(",").map((s) => s.trim()).filter(Boolean);
            onChange(itemType === "integer" || itemType === "number" ? parts.map(Number) : parts);
          }}
        />
        {help && <p className="mt-1 text-xs text-slate-400">{help}</p>}
      </div>
    );
  }

  const numeric = type === "integer" || type === "number";
  return (
    <div>
      <span className="label">{label}</span>
      <input
        className="input"
        type={numeric ? "number" : "text"}
        step={type === "integer" ? 1 : "any"}
        min={prop.minimum}
        max={prop.maximum}
        placeholder={placeholder}
        value={value === undefined || value === null ? "" : String(value)}
        disabled={disabled}
        onChange={(e) => {
          const raw = e.target.value;
          if (raw === "") return onChange(undefined);
          onChange(numeric ? Number(raw) : raw);
        }}
      />
      {help && <p className="mt-1 text-xs text-slate-400">{help}</p>}
    </div>
  );
}
