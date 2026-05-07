import { ChatOpenAI } from "@langchain/openai";
import { ChatAnthropic } from "@langchain/anthropic";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";

const LM_BASE = "https://dev.lunchmoney.app/v1";

// Add: global cancel flag (prevents ReferenceError in run/prompt)
let cancelled = false;

type LMCategory = {
  id: number;
  name: string;
  description?: string | null;
  archived?: boolean;
  is_group?: boolean;
  group_id?: number | null;
};

type LMTransaction = {
  id: number;
  date: string; // YYYY-MM-DD
  payee: string | null;
  amount: number; // positive number
  currency?: string | null;
  notes?: string | null;
  asset_id?: number | null;
  plaid_account_id?: number | null;
  account_name?: string | null;
  category_id: number | null;
  status?: string | null;
  is_group?: boolean;
  parent_id?: number | null;
  external_id?: string | null;
  plaid_metadata?:
    | string
    | {
        account_id?: string;
        account_owner?: string;
        transaction_id?: string;
        category?: string[];
        category_id?: string;
        merchant_name?: string | null;
        name?: string | null;
        counterparties?: Array<{
          confidence_level?: string;
          name?: string | null;
          type?: string | null;
        }>;
        iso_currency_code?: string | null;
        payment_channel?: string;
        payment_meta?: {
          by_order_of?: string | null;
          payee?: string | null;
          payer?: string | null;
          payment_method?: string | null;
          payment_processor?: string | null;
          ppd_id?: string | null;
          reason?: string | null;
          reference_number?: string | null;
        } | null;
        personal_finance_category?: {
          confidence_level?: string;
          primary?: string;
          detailed?: string;
        } | null;
        personal_finance_category_icon_url?: string | null;
        transaction_type?: string | null;
        pending?: boolean;
        location?: {
          address?: string;
          city?: string;
          region?: string;
          postal_code?: string;
          country?: string;
          lat?: number | null;
          lon?: number | null;
          store_number?: string | null;
        };
      }
    | null;
};

// Add a small type for suggestions
type CategorySuggestion = { name: string; justification?: string; confidence?: number | null };
type CategorizationChoice = { categoryId: number; notes: string | null };
type BulkSuggestionResult = { transactionId: number; suggestions: CategorySuggestion[] };
type BulkCategorizationChoice = CategorizationChoice & { transactionId: number };
type BulkTransactionReview = {
  transaction: LMTransaction;
  suggestions: CategorySuggestion[];
  selectedCategoryId: number | null;
};
type LMAccount = {
  id: number;
  name?: string | null;
  display_name?: string | null;
  institution_name?: string | null;
};

// Provider/model presets
type ProviderId = "openai" | "anthropic" | "google";
type ModelConfig = { name: string; temperature: number };
const DEPRECATED_MODEL_IDS = new Set([
  "claude-3-5-haiku-latest",
  "claude-3-5-haiku-20241022",
  "claude-4-sonnet-latest",
  "claude-sonnet-4-20250514",
]);

const PROVIDERS: { id: ProviderId; name: string; models: ModelConfig[]; keyHint: string }[] = [
  {
    id: "openai",
    name: "OpenAI",
    models: [
      { name: "gpt-5-mini", temperature: 1 },
      { name: "gpt-4.1-mini", temperature: 0 },
      { name: "gpt-4o-mini", temperature: 0 },
      { name: "o4-mini", temperature: 0 },
      { name: "o3-mini", temperature: 0 },
    ],
    keyHint: "sk-...",
  },
  {
    id: "anthropic",
    name: "Anthropic",
    models: [
      { name: "claude-haiku-4-5-20251001", temperature: 0 },
      { name: "claude-sonnet-4-6", temperature: 0 },
    ],
    keyHint: "anth-...",
  },
  {
    id: "google",
    name: "Google (Gemini)",
    models: [{ name: "gemini-2.5-flash", temperature: 0 }],
    keyHint: "AIza...",
  },
];

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;

// SVG icons for password toggle
const EYE_OPEN_SVG = `<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
  <path d="M12 4.5C7 4.5 2.73 7.61 1 12c1.73 4.39 6 7.5 11 7.5s9.27-3.11 11-7.5c-1.73-4.39-6-7.5-11-7.5zM12 17c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5zm0-8c-1.66 0-3 1.34-3 3s1.34 3 3 3 3-1.34 3-3-1.34-3-3-3z"/>
</svg>`;

const EYE_CLOSED_SVG = `<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
  <path d="M12 7c2.76 0 5 2.24 5 5 0 .65-.13 1.26-.36 1.83l2.92 2.92c1.51-1.26 2.7-2.89 3.43-4.75-1.73-4.39-6-7.5-11-7.5-1.4 0-2.74.25-3.98.7l2.16 2.16C10.74 7.13 11.35 7 12 7zM2 4.27l2.28 2.28.46.46C3.08 8.3 1.78 10.02 1 12c1.73 4.39 6 7.5 11 7.5 1.55 0 3.03-.3 4.38-.84l.42.42L19.73 22 21 20.73 3.27 3 2 4.27zM7.53 9.8l1.55 1.55c-.05.21-.08.43-.08.65 0 1.66 1.34 3 3 3 .22 0 .44-.03.65-.08l1.55 1.55c-.67.33-1.41.53-2.2.53-2.76 0-5-2.24-5-5 0-.79.2-1.53.53-2.2zm4.31-.78l3.15 3.15.02-.16c0-1.66-1.34-3-3-3l-.17.01z"/>
</svg>`;

// Password toggle functionality
function setupPasswordToggles() {
  const toggleButtons = document.querySelectorAll(".password-toggle");

  toggleButtons.forEach(button => {
    button.addEventListener("click", () => {
      const targetId = button.getAttribute("data-target");
      const input = document.getElementById(targetId!) as HTMLInputElement;

      if (input.type === "password") {
        // Show password
        input.type = "text";
        button.innerHTML = EYE_CLOSED_SVG;
        button.setAttribute("aria-label", "Hide password");
      } else {
        // Hide password
        input.type = "password";
        button.innerHTML = EYE_OPEN_SVG;
        button.setAttribute("aria-label", "Show password");
      }
    });
  });
}

// Helper function to parse Plaid metadata
function parsePlaidMetadata(metadata: string | object | null | undefined): any {
  if (!metadata) return null;
  if (typeof metadata === "string") {
    try {
      return JSON.parse(metadata);
    } catch (e) {
      console.warn("Failed to parse Plaid metadata:", e);
      return null;
    }
  }
  return metadata as any;
}

const log = (msg: string, cls: "ok" | "warn" | "err" | "" = "") => {
  const el = $("#log");
  // Ensure assistive tech picks up new lines
  if (!el.getAttribute("role")) {
    el.setAttribute("role", "log");
    el.setAttribute("aria-live", "polite");
  }

  const line = document.createElement("div");
  line.className = `log-line${cls ? " " + cls : ""}`;

  const time = document.createElement("span");
  time.className = "log-time";
  time.textContent = new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });

  const level = document.createElement("span");
  level.className = `log-level ${cls || "info"}`;
  level.textContent =
    cls === "ok" ? "OK" : cls === "warn" ? "WARN" : cls === "err" ? "ERROR" : "INFO";

  const message = document.createElement("span");
  message.className = "log-msg";
  message.textContent = msg;

  line.appendChild(time);
  line.appendChild(level);
  line.appendChild(message);

  el.appendChild(line);
  el.scrollTop = el.scrollHeight;
};

// Add: progress bar helper (prevents crash at run start)
function setBar(pct: number) {
  const el = document.querySelector("#bar") as HTMLElement | null;
  if (el) el.style.width = `${Math.max(0, Math.min(100, pct))}%`;
}

// Add: small helpers for safe HTML and colored amount formatting
function esc(s: string | null | undefined): string {
  return (s ?? "").replace(
    /[&<>"']/g,
    ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]!
  );
}

// Constrain dynamic image URLs to safe schemes and image data URIs
function safeImageSrc(url: string | null | undefined): string | null {
  if (!url) return null;
  try {
    const u = new URL(url, location.origin);
    if (u.protocol === "https:") return u.toString();
    if (u.protocol === "data:") return /^data:image\//i.test(url) ? url : null;
    return null;
  } catch {
    return null;
  }
}

function formatAmountHTML(amount: number, currency?: string | null): string {
  const code = currency || "USD";
  const fmt = new Intl.NumberFormat(undefined, { style: "currency", currency: code });
  const cls = amount < 0 ? "inc" : "exp"; // negative -> income/credit (green), else expense/debit (red)
  return `<span class="amt ${cls}">${fmt.format(amount)}</span>`;
}

// New: plain-text currency formatter for logs
function formatAmountText(amount: number, currency?: string | null): string {
  const code = currency || "USD";
  return new Intl.NumberFormat(undefined, { style: "currency", currency: code }).format(amount);
}

// Apply theme to <html> via data-theme; "system" keeps CSS media query in control
type ThemeMode = "system" | "light" | "dark";

function applyTheme(theme: ThemeMode) {
  document.documentElement.setAttribute("data-theme", theme);
}

function nextTheme(t: ThemeMode): ThemeMode {
  return t === "system" ? "light" : t === "light" ? "dark" : "system";
}

function updateThemeToggleUI(btn: HTMLButtonElement, theme: ThemeMode) {
  const icon = theme === "dark" ? "🌙" : theme === "light" ? "☀️" : "🖥️";
  const title =
    theme === "dark" ? "Theme: Dark" : theme === "light" ? "Theme: Light" : "Theme: System";
  btn.textContent = icon;
  btn.title = title;
  btn.setAttribute("aria-label", title);
}

// --- Provider/model UI helpers ---
function populateProviderSelect() {
  const sel = $("#provider") as HTMLSelectElement;
  sel.innerHTML = "";
  for (const p of PROVIDERS) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.name;
    sel.appendChild(opt);
  }
}

function populateModelSelect(providerId: ProviderId, preselect?: string) {
  const sel = $("#model") as HTMLSelectElement;
  sel.innerHTML = "";
  const p = PROVIDERS.find(x => x.id === providerId) ?? PROVIDERS[0];

  // Add predefined models
  for (const m of p.models) {
    const opt = document.createElement("option");
    opt.value = m.name;
    opt.textContent = m.name;
    if (preselect && preselect === m.name) opt.selected = true;
    sel.appendChild(opt);
  }

  // If there's a saved custom model, add it
  const savedCustomModel = localStorage.getItem("custom_model");
  if (savedCustomModel && savedCustomModel.trim() && !DEPRECATED_MODEL_IDS.has(savedCustomModel)) {
    const customModelOpt = document.createElement("option");
    customModelOpt.value = savedCustomModel;
    customModelOpt.textContent = savedCustomModel;
    if (preselect === savedCustomModel) customModelOpt.selected = true;
    sel.appendChild(customModelOpt);
  }

  // Add custom option
  const customOpt = document.createElement("option");
  customOpt.value = "custom";
  customOpt.textContent = "Custom model...";
  sel.appendChild(customOpt);

  if (sel.selectedIndex < 0 && sel.firstChild && sel instanceof HTMLSelectElement) {
    sel.selectedIndex = 0;
  }
}

function updateKeyPlaceholder(providerId: ProviderId) {
  const input = $("#openaiKey") as HTMLInputElement;
  const p = PROVIDERS.find(x => x.id === providerId) ?? PROVIDERS[0];
  input.placeholder = `${p.keyHint}`;
}

function getModelTemperature(providerId: ProviderId, modelName: string): number {
  const provider = PROVIDERS.find(x => x.id === providerId) ?? PROVIDERS[0];
  const model = provider.models.find(m => m.name === modelName);
  return model?.temperature ?? 0;
}

function setupModelSelectHandlers() {
  const modelSel = $("#model") as HTMLSelectElement;
  const customInput = $("#customModel") as HTMLInputElement;

  const handleModelChange = () => {
    if (modelSel.value === "custom") {
      customInput.style.display = "block";
      customInput.focus();
    } else {
      customInput.style.display = "none";
    }
  };

  const handleCustomModelInput = () => {
    const customModelName = customInput.value.trim();
    if (customModelName) {
      // Remove any existing custom model entries (except the "Custom model..." option)
      const provider = ($("#provider") as HTMLSelectElement).value as ProviderId;
      const existingCustomOptions = Array.from(modelSel.options).filter(
        opt =>
          opt.value !== "custom" &&
          !PROVIDERS.find(p => p.id === provider)?.models.find(m => m.name === opt.value)
      );
      existingCustomOptions.forEach(opt => opt.remove());

      // Add the new custom model as an option
      const customModelOpt = document.createElement("option");
      customModelOpt.value = customModelName;
      customModelOpt.textContent = customModelName;
      customModelOpt.selected = true;

      // Insert before the "Custom model..." option
      const customOption = Array.from(modelSel.options).find(opt => opt.value === "custom");
      if (customOption) {
        modelSel.insertBefore(customModelOpt, customOption);
      }

      // Hide the custom input and save to localStorage
      customInput.style.display = "none";
      localStorage.setItem("custom_model", customModelName);
      localStorage.setItem("llm_model", customModelName);
    }
  };

  customInput.addEventListener("blur", handleCustomModelInput);
  customInput.addEventListener("keydown", e => {
    if (e.key === "Enter") {
      handleCustomModelInput();
    }
  });

  modelSel.addEventListener("change", handleModelChange);
  handleModelChange(); // Initialize state
}

function getSelectedModel(): string {
  const modelSel = $("#model") as HTMLSelectElement;
  const customInput = $("#customModel") as HTMLInputElement;

  if (modelSel.value === "custom") {
    return customInput.value.trim();
  }
  return modelSel.value;
}

// --- Lunch Money API helpers ---
function twoMonthsRange(): { start: string; end: string } {
  const end = new Date();
  const start = new Date();
  start.setMonth(start.getMonth() - 2);
  const fmt = (d: Date) =>
    `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  return { start: fmt(start), end: fmt(end) };
}

async function lmFetch<T>(token: string, path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${LM_BASE}${path}`, {
    ...init,
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Lunch Money HTTP ${res.status}: ${body}`);
  }
  return res.json() as Promise<T>;
}

async function getCategories(token: string): Promise<LMCategory[]> {
  const data = await lmFetch<{ categories: LMCategory[] }>(token, "/categories");
  return (data.categories || []).filter(c => !c.is_group && !c.archived);
}

type AccountNameLookup = {
  assetNames: Map<number, string>;
  plaidAccountNames: Map<number, string>;
};

function accountDisplayName(account: LMAccount): string {
  return (
    account.display_name || account.name || account.institution_name || `Account ${account.id}`
  );
}

async function getAccountNameLookup(token: string): Promise<AccountNameLookup> {
  const lookup: AccountNameLookup = {
    assetNames: new Map(),
    plaidAccountNames: new Map(),
  };

  try {
    const data = await lmFetch<{ assets: LMAccount[] }>(token, "/assets");
    for (const account of data.assets || []) {
      lookup.assetNames.set(account.id, accountDisplayName(account));
    }
  } catch (error) {
    console.warn("Could not fetch manual account names", error);
  }

  try {
    const data = await lmFetch<{ plaid_accounts: LMAccount[] }>(token, "/plaid_accounts");
    for (const account of data.plaid_accounts || []) {
      lookup.plaidAccountNames.set(account.id, accountDisplayName(account));
    }
  } catch (error) {
    console.warn("Could not fetch Plaid account names", error);
  }

  return lookup;
}

function attachAccountNames(
  transactions: LMTransaction[],
  lookup: AccountNameLookup
): LMTransaction[] {
  return transactions.map(transaction => ({
    ...transaction,
    account_name:
      (transaction.asset_id ? lookup.assetNames.get(transaction.asset_id) : undefined) ||
      (transaction.plaid_account_id
        ? lookup.plaidAccountNames.get(transaction.plaid_account_id)
        : undefined) ||
      null,
  }));
}

async function getTransactions(
  token: string,
  start: string,
  end: string
): Promise<LMTransaction[]> {
  const params = new URLSearchParams({
    start_date: start,
    end_date: end,
    is_group: "false",
    limit: "500",
  });
  const data = await lmFetch<{ transactions: LMTransaction[] }>(
    token,
    `/transactions?${params.toString()}`
  );
  return (data.transactions || []).filter(t => !t.is_group && t.category_id === null);
}

async function updateTransaction(
  token: string,
  id: number,
  choice: CategorizationChoice
): Promise<void> {
  await lmFetch(token, `/transactions/${id}`, {
    method: "PUT",
    body: JSON.stringify({
      transaction: {
        category_id: choice.categoryId,
        notes: choice.notes,
      },
    }),
  });
}

// --- Prompt building ---
function buildSystemPrompt(categories: LMCategory[]): string {
  const categoriesWithIds = categories.map(c => {
    let categoryInfo = `"${c.name}" (ID: ${c.id})`;
    if (c.description && c.description.trim()) {
      categoryInfo += ` - ${c.description.trim()}`;
    }
    return categoryInfo;
  });

  return [
    "You categorize personal finance transactions.",
    "",
    "CRITICAL REQUIREMENTS:",
    "- You MUST ONLY choose category names from the EXACT list provided below",
    "- Category names must match EXACTLY - character for character, including punctuation and spacing",
    "- DO NOT create new categories, split compound categories, or use variations",
    "- DO NOT use similar-sounding names that aren't in the list",
    "- If unsure, pick the closest match from the provided list",
    "",
    "EXAMPLE: If the list contains 'Gas, Transportation', you must use 'Gas, Transportation' exactly - NEVER 'Gas' or 'Transportation' separately.",
    "",
    "Return ONLY valid JSON with this exact structure:",
    `{ "suggestions": [`,
    `  { "name": "<EXACT category name from the list below>", "justification": "<short reason>", "confidence": 0.85 }`,
    `] }`,
    "",
    "REQUIREMENTS:",
    "- Include 3 suggestions, sorted by confidence (highest first)",
    "- Category names must be EXACT matches from the list below",
    "- Confidence should be 0.0-1.0 (not percentages)",
    "- Keep justifications to one sentence",
    "",
    "AVAILABLE CATEGORIES (you must choose from this exact list):",
    "Note: Some categories include descriptions to help you understand their purpose.",
    "",
    categoriesWithIds.join("\n"),
    "",
    "Remember: Use the EXACT category name as shown above. Do not modify, abbreviate, or create variations.",
  ]
    .filter(Boolean)
    .join("\n");
}

function buildTransactionPrompt(t: LMTransaction): string {
  const plaidMeta = parsePlaidMetadata(t.plaid_metadata);

  const plaidCategory = plaidMeta?.category?.join(", ") || "Unknown";
  const loc = plaidMeta?.location;
  const location = [loc?.city, loc?.region].filter(Boolean).join(", ") || "Unknown";
  const merchant = plaidMeta?.merchant_name || plaidMeta?.name || t.payee || "Unknown";
  const pfcPrimary = plaidMeta?.personal_finance_category?.primary;
  const pfcDetailed = plaidMeta?.personal_finance_category?.detailed;
  const _pfc =
    pfcPrimary || pfcDetailed
      ? `${pfcPrimary ?? ""}${pfcPrimary && pfcDetailed ? " > " : ""}${pfcDetailed ?? ""}`
      : "Unknown";
  const _channel = plaidMeta?.payment_channel || "Unknown";
  const counterparties = plaidMeta?.counterparties || [];
  const allCounterparties = counterparties
    .map(
      (cp: { name: string; type: string; confidence_level: string }) =>
        `${cp.name} (${cp.type}, ${cp.confidence_level})`
    )
    .join("; ");
  const transactionType = plaidMeta?.transaction_type || "";
  const pfcConfidence = plaidMeta?.personal_finance_category?.confidence_level || "";
  const catId = plaidMeta?.category_id || "";
  const pending =
    plaidMeta?.pending === true ? "true" : plaidMeta?.pending === false ? "false" : "unknown";

  return [
    "Please categorize this transaction:",
    "",
    `- Payee: ${t.payee ?? "Unknown"}`,
    `- Merchant: ${merchant}`,
    `- Amount: ${t.amount}`,
    `- Currency: ${t.currency ?? plaidMeta?.iso_currency_code ?? ""}`,
    `- Date: ${t.date}`,
    `- Account: ${t.account_name ?? "Unknown"}`,
    `- Notes: ${t.notes ?? ""}`,
    `- Plaid Category: ${plaidCategory}${catId ? ` (#${catId})` : ""}`,
    `- Personal Finance Category: ${_pfc}${pfcConfidence ? ` (${pfcConfidence} confidence)` : ""}`,
    `- Payment Channel: ${_channel}`,
    transactionType ? `- Transaction Type: ${transactionType}` : undefined,
    allCounterparties
      ? `- ${counterparties.length === 1 ? "Counterparty" : "Counterparties"}: ${allCounterparties}`
      : undefined,
    `- Location: ${location}`,
    `- Pending: ${pending}`,
  ]
    .filter(Boolean)
    .join("\n");
}

function buildBatchTransactionPrompt(transactions: LMTransaction[]): string {
  return [
    "Please categorize these transactions.",
    "Return ONLY valid JSON. Do not wrap it in Markdown fences or include commentary.",
    "Use this exact JSON shape:",
    `{ "results": { "123": [ { "name": "Exact Category", "justification": "Short reason", "confidence": 0.85 } ] } }`,
    "The result keys must be transaction IDs as strings.",
    "Include exactly 3 suggestions per transaction, sorted by confidence.",
    "Use only exact category names from the provided list.",
    "",
    "TRANSACTIONS:",
    transactions
      .map(t => {
        const plaidMeta = parsePlaidMetadata(t.plaid_metadata);
        const merchant = plaidMeta?.merchant_name || plaidMeta?.name || t.payee || "Unknown";
        const plaidCategory = plaidMeta?.category?.join(", ") || "Unknown";
        const currency = t.currency ?? plaidMeta?.iso_currency_code ?? "";
        return [
          `ID: ${t.id}`,
          `Payee: ${t.payee ?? "Unknown"}`,
          `Merchant: ${merchant}`,
          `Amount: ${t.amount}`,
          `Currency: ${currency}`,
          `Date: ${t.date}`,
          `Account: ${t.account_name ?? "Unknown"}`,
          `Notes: ${t.notes ?? ""}`,
          `Plaid Category: ${plaidCategory}`,
        ].join(" | ");
      })
      .join("\n"),
  ].join("\n");
}

// --- LangChain-powered suggestions ---
async function chooseCategoryOptions(
  provider: ProviderId,
  model: string,
  apiKey: string,
  systemPrompt: string,
  transactionPrompt: string
): Promise<CategorySuggestion[]> {
  let llm:
    | InstanceType<typeof ChatOpenAI>
    | InstanceType<typeof ChatAnthropic>
    | InstanceType<typeof ChatGoogleGenerativeAI>;

  const temperature = getModelTemperature(provider, model);

  if (provider === "openai") {
    llm = new ChatOpenAI({ apiKey, model, temperature });
  } else if (provider === "anthropic") {
    llm = new ChatAnthropic({
      apiKey: apiKey,
      modelName: model,
      temperature: temperature,
      clientOptions: {
        dangerouslyAllowBrowser: true,
      },
    });
    (llm as unknown as { topP?: number }).topP = undefined;
  } else {
    llm = new ChatGoogleGenerativeAI({ apiKey, model, temperature });
  }

  // Check if cancelled before making API call
  if (cancelled) {
    throw new Error("Operation cancelled");
  }

  const result = await llm.invoke([
    {
      role: "system",
      content: systemPrompt,
    },
    { role: "user", content: transactionPrompt },
  ]);

  // Check if cancelled after API call
  if (cancelled) {
    throw new Error("Operation cancelled");
  }
  // log the JSON result
  const content = Array.isArray((result as { content?: unknown }).content)
    ? (result as { content: { text?: string }[] }).content
        .map((c: { text?: string }) => (typeof c?.text === "string" ? c.text : String(c ?? "")))
        .join("\n")
    : String((result as { content?: unknown }).content ?? "");

  const raw = content.trim();
  if (!raw) return [];

  // Reuse the existing robust JSON extraction
  const m = /```(?:json)?\s*([\s\S]*?)\s*```/i.exec(raw);
  const jsonText = (m ? m[1] : raw).trim();

  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch {
    const start = jsonText.indexOf("{");
    const end = jsonText.lastIndexOf("}");
    if (start >= 0 && end > start) {
      parsed = JSON.parse(jsonText.slice(start, end + 1));
    } else {
      return [];
    }
  }

  const arr: CategorySuggestion[] = Array.isArray((parsed as any)?.suggestions)
    ? (parsed as any).suggestions
    : [];
  return arr
    .map(s => ({
      name: String(s?.name ?? "").trim(),
      justification: s?.justification ? String(s.justification).trim() : undefined,
      confidence: typeof s?.confidence === "number" ? s.confidence : null,
    }))
    .filter(s => s.name.length > 0)
    .slice(0, 3);
}

// --- Category matching & modal helpers ---
function matchCategoryId(name: string, categories: LMCategory[]): number | null {
  // First try exact match (case-sensitive)
  let found = categories.find(c => c.name === name);
  if (found) return found.id;

  // Then try case-insensitive exact match
  found = categories.find(c => c.name.toLowerCase() === name.toLowerCase());
  if (found) return found.id;

  // Only use fuzzy matching as last resort, but warn about it
  const lo = name.toLowerCase();
  found = categories.find(
    c => c.name.toLowerCase().includes(lo) || lo.includes(c.name.toLowerCase())
  );
  if (found) {
    console.warn(
      `Category suggestion "${name}" did not match exactly. Using "${found.name}" instead.`
    );
  }
  return found ? found.id : null;
}

function suggestionFromUnknown(value: any): CategorySuggestion {
  return {
    name: String(value?.name ?? "").trim(),
    justification: value?.justification ? String(value.justification).trim() : undefined,
    confidence: typeof value?.confidence === "number" ? value.confidence : null,
  };
}

function parseBulkSuggestionResponse(raw: string): BulkSuggestionResult[] {
  const fenced = /```(?:json)?\s*([\s\S]*?)\s*```/i.exec(raw);
  const jsonText = (fenced ? fenced[1] : raw).trim();
  const candidates = [jsonText];
  const start = jsonText.indexOf("{");
  const end = jsonText.lastIndexOf("}");
  if (start >= 0 && end > start) {
    candidates.push(jsonText.slice(start, end + 1));
  }

  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(candidate);
      const results = (parsed as any)?.results;
      if (results && typeof results === "object" && !Array.isArray(results)) {
        return Object.entries(results)
          .map(([id, suggestions]) => ({
            transactionId: Number(id),
            suggestions: (Array.isArray(suggestions) ? suggestions : [])
              .map(suggestionFromUnknown)
              .filter((suggestion: CategorySuggestion) => suggestion.name.length > 0)
              .slice(0, 3),
          }))
          .filter((item: BulkSuggestionResult) => Number.isFinite(item.transactionId));
      }

      const arr = Array.isArray((parsed as any)?.transactions) ? (parsed as any).transactions : [];
      return arr
        .map((item: any) => ({
          transactionId: Number(item?.id),
          suggestions: (Array.isArray(item?.suggestions) ? item.suggestions : [])
            .map(suggestionFromUnknown)
            .filter((suggestion: CategorySuggestion) => suggestion.name.length > 0)
            .slice(0, 3),
        }))
        .filter((item: BulkSuggestionResult) => Number.isFinite(item.transactionId));
    } catch (error) {
      console.warn("Failed to parse bulk AI JSON candidate", error, candidate);
    }
  }

  return [];
}

async function chooseBatchCategoryOptions(
  provider: ProviderId,
  model: string,
  apiKey: string,
  systemPrompt: string,
  transactionPrompt: string
): Promise<BulkSuggestionResult[]> {
  let llm:
    | InstanceType<typeof ChatOpenAI>
    | InstanceType<typeof ChatAnthropic>
    | InstanceType<typeof ChatGoogleGenerativeAI>;

  const temperature = getModelTemperature(provider, model);

  if (provider === "openai") {
    llm = new ChatOpenAI({ apiKey, model, temperature });
  } else if (provider === "anthropic") {
    llm = new ChatAnthropic({
      apiKey: apiKey,
      modelName: model,
      temperature: temperature,
      clientOptions: {
        dangerouslyAllowBrowser: true,
      },
    });
    (llm as unknown as { topP?: number }).topP = undefined;
  } else {
    llm = new ChatGoogleGenerativeAI({ apiKey, model, temperature });
  }

  if (cancelled) {
    throw new Error("Operation cancelled");
  }

  const result = await llm.invoke([
    {
      role: "system",
      content: systemPrompt,
    },
    { role: "user", content: transactionPrompt },
  ]);

  if (cancelled) {
    throw new Error("Operation cancelled");
  }

  const content = Array.isArray((result as { content?: unknown }).content)
    ? (result as { content: { text?: string }[] }).content
        .map((c: { text?: string }) => (typeof c?.text === "string" ? c.text : String(c ?? "")))
        .join("\n")
    : String((result as { content?: unknown }).content ?? "");

  const raw = content.trim();
  if (!raw) return [];

  console.debug("Raw bulk AI response", raw);
  return parseBulkSuggestionResponse(raw);
}

function validateCategorySuggestions(
  suggestions: CategorySuggestion[],
  categories: LMCategory[]
): CategorySuggestion[] {
  const validCategoryNames = new Set(categories.map(c => c.name));

  return suggestions.filter(suggestion => {
    const isValid = validCategoryNames.has(suggestion.name);
    if (!isValid) {
      console.warn(`Invalid category suggestion: "${suggestion.name}" is not in the category list`);
    }
    return isValid;
  });
}

function setBulkDialogMode(enabled: boolean) {
  $("#dialog").classList.toggle("bulk-dialog", enabled);
}

function openModal() {
  $("#modal").classList.add("show");
  $("#modal").setAttribute("aria-hidden", "false");
}

function closeModal() {
  $("#modal").classList.remove("show");
  $("#modal").setAttribute("aria-hidden", "true");
  setBulkDialogMode(false);
  hideModalLoading(); // Clear loading state when modal closes
}

function showModalLoading(text = "Processing...") {
  const loadingEl = $("#modalLoading");
  const textEl = $("#loadingText");
  textEl.textContent = text;
  textEl.style.color = ""; // Reset color
  // Hide text element if empty
  textEl.style.display = text ? "block" : "none";
  loadingEl.classList.add("show");
}

function hideModalLoading() {
  $("#modalLoading").classList.remove("show");
}

function clearSelect(select: HTMLSelectElement) {
  while (select.firstChild) select.removeChild(select.firstChild);
}

function populateCategorySelect(
  select: HTMLSelectElement,
  categories: LMCategory[],
  preselectId?: number | null
) {
  clearSelect(select);
  const optNone = document.createElement("option");
  optNone.value = "";
  optNone.textContent = "— Choose a category —";
  select.appendChild(optNone);

  const sorted = [...categories].sort((a, b) => a.name.localeCompare(b.name));
  for (const c of sorted) {
    const opt = document.createElement("option");
    opt.value = String(c.id);
    opt.textContent = c.name;
    if (preselectId && c.id === preselectId) opt.selected = true;
    select.appendChild(opt);
  }
}

// eslint-disable-next-line @typescript-eslint/no-unused-vars
function logTransactionDetails(t: LMTransaction): string {
  const plaidMeta = parsePlaidMetadata(t.plaid_metadata);
  const merchant = plaidMeta?.merchant_name || plaidMeta?.name || t.payee || "Unknown";
  const pfcPrimary = plaidMeta?.personal_finance_category?.primary;
  const pfcDetailed = plaidMeta?.personal_finance_category?.detailed;
  const pfc =
    pfcPrimary || pfcDetailed
      ? `${pfcPrimary ?? ""}${pfcPrimary && pfcDetailed ? ">" : ""}${pfcDetailed ?? ""}`
      : "";
  const channel = plaidMeta?.payment_channel || "";
  const plaidCategory = plaidMeta?.category?.join(", ") || "";
  const currencyCode = t.currency ?? plaidMeta?.iso_currency_code ?? "USD";

  const base = `${esc(t.date)} • ${esc(merchant)} • ${formatAmountHTML(t.amount, currencyCode)}`;
  const extras = [
    plaidCategory ? `Plaid Category: ${esc(plaidCategory)}` : "",
    pfc ? `Personal Finance Category: ${esc(pfc)}` : "",
    channel ? `Channel: ${esc(channel)}` : "",
  ]
    .filter(Boolean)
    .join(" • ");
  return extras ? `${base} • ${extras}` : base;
}

function renderTransactionCard(container: HTMLElement, t: LMTransaction): void {
  const plaidMeta = parsePlaidMetadata(t.plaid_metadata);
  const merchant = t.payee || plaidMeta?.merchant_name || plaidMeta?.name || "Unknown";
  const pfcPrimary = plaidMeta?.personal_finance_category?.primary;
  const pfcDetailed = plaidMeta?.personal_finance_category?.detailed;
  const _pfc =
    pfcPrimary || pfcDetailed
      ? `${pfcPrimary ?? ""}${pfcPrimary && pfcDetailed ? " > " : ""}${pfcDetailed ?? ""}`
      : "";
  const _channel = plaidMeta?.payment_channel || "";
  const plaidCategory = plaidMeta?.category?.join(", ") || "";
  const currencyCode = t.currency ?? plaidMeta?.iso_currency_code ?? "USD";
  const location = plaidMeta?.location;
  const _locationStr = location ? [location.city, location.region].filter(Boolean).join(", ") : "";

  // Clear target
  while (container.firstChild) container.removeChild(container.firstChild);

  const header = document.createElement("div");
  header.className = "tx-header";
  const mEl = document.createElement("div");
  mEl.className = "tx-merchant";
  mEl.textContent = merchant;
  const dEl = document.createElement("div");
  dEl.className = "tx-date";
  dEl.textContent = t.date;
  header.appendChild(mEl);
  header.appendChild(dEl);
  container.appendChild(header);

  const details = document.createElement("div");
  details.className = "tx-details";

  const rowAmt = document.createElement("div");
  rowAmt.className = "tx-detail-row";
  const lAmt = document.createElement("span");
  lAmt.className = "tx-detail-label";
  lAmt.textContent = "Amount:";
  const vAmt = document.createElement("span");
  vAmt.className = "tx-detail-value";
  // Only static markup + number formatting
  vAmt.innerHTML = formatAmountHTML(t.amount, currencyCode);
  rowAmt.appendChild(lAmt);
  rowAmt.appendChild(vAmt);
  details.appendChild(rowAmt);

  if (t.account_name) {
    const rowAccount = document.createElement("div");
    rowAccount.className = "tx-detail-row";
    const lAccount = document.createElement("span");
    lAccount.className = "tx-detail-label";
    lAccount.textContent = "Account:";
    const vAccount = document.createElement("span");
    vAccount.className = "tx-detail-value";
    vAccount.textContent = t.account_name;
    rowAccount.appendChild(lAccount);
    rowAccount.appendChild(vAccount);
    details.appendChild(rowAccount);
  }

  if (plaidCategory) {
    const rowPlaid = document.createElement("div");
    rowPlaid.className = "tx-detail-row";
    const lPlaid = document.createElement("span");
    lPlaid.className = "tx-detail-label";
    lPlaid.textContent = "Plaid Category:";
    const vPlaid = document.createElement("span");
    vPlaid.className = "tx-detail-value";
    vPlaid.textContent = plaidCategory;
    rowPlaid.appendChild(lPlaid);
    rowPlaid.appendChild(vPlaid);
    details.appendChild(rowPlaid);
  }

  container.appendChild(details);
}

function categoryOptionLabel(suggestion: CategorySuggestion): string {
  const rawConf =
    typeof suggestion.confidence === "number" && Number.isFinite(suggestion.confidence)
      ? suggestion.confidence
      : null;
  const norm = rawConf === null ? null : rawConf > 1 ? rawConf / 100 : rawConf;
  const confidence = norm === null ? "" : ` (${Math.round(Math.max(0, Math.min(1, norm)) * 100)}%)`;
  return `${suggestion.name}${confidence}`;
}

function populateBulkCategorySelect(
  select: HTMLSelectElement,
  categories: LMCategory[],
  suggestions: CategorySuggestion[],
  selectedCategoryId: number | null
) {
  clearSelect(select);

  const optNone = document.createElement("option");
  optNone.value = "";
  optNone.textContent = "— Choose a category —";
  select.appendChild(optNone);

  const validSuggestions = suggestions
    .map(suggestion => ({ suggestion, categoryId: matchCategoryId(suggestion.name, categories) }))
    .filter((item): item is { suggestion: CategorySuggestion; categoryId: number } =>
      Boolean(item.categoryId)
    );

  if (validSuggestions.length) {
    const suggestedGroup = document.createElement("optgroup");
    suggestedGroup.label = "AI recommendations";
    for (const { suggestion, categoryId } of validSuggestions) {
      const opt = document.createElement("option");
      opt.value = String(categoryId);
      opt.textContent = categoryOptionLabel(suggestion);
      suggestedGroup.appendChild(opt);
    }
    select.appendChild(suggestedGroup);
  }

  const allGroup = document.createElement("optgroup");
  allGroup.label = "All categories";
  const sorted = [...categories].sort((a, b) => a.name.localeCompare(b.name));
  for (const category of sorted) {
    const opt = document.createElement("option");
    opt.value = String(category.id);
    opt.textContent = category.name;
    allGroup.appendChild(opt);
  }
  select.appendChild(allGroup);

  if (selectedCategoryId) {
    select.value = String(selectedCategoryId);
  }
}

function renderBulkReview(
  container: HTMLElement,
  reviews: BulkTransactionReview[],
  categories: LMCategory[]
) {
  while (container.firstChild) container.removeChild(container.firstChild);

  const toolbar = document.createElement("div");
  toolbar.className = "bulk-toolbar";
  const summary = document.createElement("div");
  summary.className = "muted";
  summary.textContent = `${reviews.length} transactions ready for review`;
  const actions = document.createElement("div");
  actions.className = "bulk-toolbar-actions";
  const selectAll = document.createElement("button");
  selectAll.type = "button";
  selectAll.className = "ghost";
  selectAll.textContent = "Select all";
  const clearAll = document.createElement("button");
  clearAll.type = "button";
  clearAll.className = "ghost";
  clearAll.textContent = "Clear selection";
  actions.appendChild(selectAll);
  actions.appendChild(clearAll);
  toolbar.appendChild(summary);
  toolbar.appendChild(actions);
  container.appendChild(toolbar);

  const list = document.createElement("div");
  list.className = "bulk-list";
  container.appendChild(list);

  const setAllChecked = (checked: boolean) => {
    for (const checkbox of Array.from(list.querySelectorAll<HTMLInputElement>(".bulk-check"))) {
      checkbox.checked = checked;
    }
  };
  selectAll.addEventListener("click", () => setAllChecked(true));
  clearAll.addEventListener("click", () => setAllChecked(false));

  for (const review of reviews) {
    const transaction = review.transaction;
    const plaidMeta = parsePlaidMetadata(transaction.plaid_metadata);
    const currencyCode = transaction.currency ?? plaidMeta?.iso_currency_code ?? "USD";

    const row = document.createElement("div");
    row.className = "bulk-row";

    const updateLabel = document.createElement("label");
    updateLabel.className = "bulk-update-label";
    const checkbox = document.createElement("input");
    checkbox.className = "bulk-check";
    checkbox.type = "checkbox";
    checkbox.dataset.transactionId = String(transaction.id);
    const updateText = document.createElement("span");
    updateText.textContent = "Update";
    updateLabel.appendChild(checkbox);
    updateLabel.appendChild(updateText);
    row.appendChild(updateLabel);

    const main = document.createElement("div");
    main.className = "bulk-row-main";

    const rowSummary = document.createElement("div");
    rowSummary.className = "bulk-row-summary";
    const fields = [
      ["Date", transaction.date],
      ["Payee", transaction.payee ?? "Unknown"],
      ["Amount", formatAmountText(transaction.amount, currencyCode)],
      ["Account", transaction.account_name ?? "Unknown"],
    ];
    for (const [label, value] of fields) {
      const field = document.createElement("div");
      const labelEl = document.createElement("span");
      labelEl.className = "bulk-field-label";
      labelEl.textContent = label;
      const valueEl = document.createElement("span");
      valueEl.className = "bulk-field-value";
      valueEl.textContent = value;
      field.appendChild(labelEl);
      field.appendChild(valueEl);
      rowSummary.appendChild(field);
    }
    main.appendChild(rowSummary);

    const controls = document.createElement("div");
    controls.className = "bulk-controls";

    const categoryWrap = document.createElement("div");
    const categoryLabel = document.createElement("label");
    categoryLabel.textContent = "Category";
    const categorySelect = document.createElement("select");
    categorySelect.dataset.transactionId = String(transaction.id);
    populateBulkCategorySelect(
      categorySelect,
      categories,
      review.suggestions,
      review.selectedCategoryId
    );
    categoryWrap.appendChild(categoryLabel);
    categoryWrap.appendChild(categorySelect);
    controls.appendChild(categoryWrap);

    const notesWrap = document.createElement("div");
    notesWrap.className = "bulk-notes-wrap";
    const notesLabel = document.createElement("label");
    notesLabel.textContent = "Notes";
    const notesInput = document.createElement("input");
    notesInput.type = "text";
    notesInput.className = "bulk-notes";
    notesInput.dataset.transactionId = String(transaction.id);
    notesInput.value = transaction.notes ?? "";
    notesWrap.appendChild(notesLabel);
    notesWrap.appendChild(notesInput);
    controls.appendChild(notesWrap);

    main.appendChild(controls);
    row.appendChild(main);
    list.appendChild(row);
  }
}

async function promptBulkCategoryBatchWithLoading(
  transactions: LMTransaction[],
  categories: LMCategory[],
  provider: ProviderId,
  model: string,
  apiKey: string,
  systemPrompt: string,
  batchNumber: number,
  totalBatches: number
): Promise<BulkCategorizationChoice[] | null> {
  setBulkDialogMode(true);
  const txPreview = $("#txPreview");
  const suggestWrap = $("#suggestWrap");
  const select = $("#catSelect") as HTMLSelectElement;
  const notesInput = $("#notesInput") as HTMLInputElement;
  const modalTitle = $("#modalTitle");
  const btnSave = $("#saveBtn") as HTMLButtonElement;
  const btnSkip = $("#skipBtn") as HTMLButtonElement;
  const btnCancelModal = $("#cancelBtnModal") as HTMLButtonElement;

  modalTitle.textContent = `Bulk Categorize (batch ${batchNumber}/${totalBatches})`;
  modalTitle.style.color = "";
  btnSave.textContent = "Submit Changes";
  btnSkip.textContent = "Skip Batch";
  btnSave.disabled = true;
  select.style.display = "none";
  notesInput.style.display = "none";
  suggestWrap.textContent = "";
  txPreview.textContent = "";
  txPreview.className = "";

  openModal();
  showModalLoading("Getting AI recommendations...");

  try {
    const rawSuggestions = await chooseBatchCategoryOptions(
      provider,
      model,
      apiKey,
      systemPrompt,
      buildBatchTransactionPrompt(transactions)
    );
    const suggestionMap = new Map<number, CategorySuggestion[]>(
      rawSuggestions.map(result => [
        result.transactionId,
        validateCategorySuggestions(result.suggestions, categories),
      ])
    );
    const reviews = transactions.map(transaction => {
      const suggestions = suggestionMap.get(transaction.id) || [];
      const selectedCategoryId = suggestions[0]?.name
        ? matchCategoryId(suggestions[0].name, categories)
        : null;
      return { transaction, suggestions, selectedCategoryId };
    });

    hideModalLoading();
    btnSave.disabled = false;
    renderBulkReview(txPreview, reviews, categories);

    return await new Promise<BulkCategorizationChoice[] | null>(resolve => {
      const onSave = () => {
        const changes: BulkCategorizationChoice[] = [];
        for (const checkbox of Array.from(
          txPreview.querySelectorAll<HTMLInputElement>(".bulk-check")
        )) {
          if (!checkbox.checked) continue;
          const transactionId = Number(checkbox.dataset.transactionId);
          const categorySelect = txPreview.querySelector<HTMLSelectElement>(
            `select[data-transaction-id="${transactionId}"]`
          );
          const rowNotesInput = txPreview.querySelector<HTMLInputElement>(
            `textarea[data-transaction-id="${transactionId}"]`
          );
          const categoryId = Number(categorySelect?.value || "");
          if (!Number.isFinite(transactionId) || !Number.isFinite(categoryId) || !categoryId) {
            continue;
          }
          changes.push({
            transactionId,
            categoryId,
            notes: rowNotesInput?.value.trim() || null,
          });
        }
        showModalLoading("Saving selected transactions...");
        cleanup();
        resolve(changes);
      };
      const onSkip = () => {
        cleanup();
        resolve([]);
      };
      const onCancel = () => {
        cancelled = true;
        cleanup();
        resolve(null);
      };
      const onKey = (event: KeyboardEvent) => {
        if (event.key === "Escape") {
          event.preventDefault();
          onCancel();
        }
      };
      const cleanup = () => {
        btnSave.removeEventListener("click", onSave);
        btnSkip.removeEventListener("click", onSkip);
        btnCancelModal.removeEventListener("click", onCancel);
        document.removeEventListener("keydown", onKey);
      };

      btnSave.addEventListener("click", onSave);
      btnSkip.addEventListener("click", onSkip);
      btnCancelModal.addEventListener("click", onCancel);
      document.addEventListener("keydown", onKey);
    });
  } catch (error) {
    hideModalLoading();
    const errorMsg = error instanceof Error ? error.message : String(error);
    log(`Error getting bulk AI suggestions: ${errorMsg}`, "err");
    modalTitle.textContent = "Bulk AI Error";
    modalTitle.style.color = "var(--color-error)";
    txPreview.className = "tx-card";
    txPreview.textContent = errorMsg;
    btnSave.disabled = true;
    return await new Promise<BulkCategorizationChoice[] | null>(resolve => {
      const onSkip = () => {
        cleanup();
        resolve([]);
      };
      const onCancel = () => {
        cancelled = true;
        cleanup();
        resolve(null);
      };
      const cleanup = () => {
        btnSkip.removeEventListener("click", onSkip);
        btnCancelModal.removeEventListener("click", onCancel);
      };
      btnSkip.addEventListener("click", onSkip);
      btnCancelModal.addEventListener("click", onCancel);
    });
  } finally {
    btnSave.textContent = "Save";
    btnSkip.textContent = "Skip";
    select.style.display = "";
    notesInput.style.display = "";
  }
}

async function promptUserForCategoryWithLoading(
  t: LMTransaction,
  categories: LMCategory[],
  provider: ProviderId,
  model: string,
  apiKey: string,
  systemPrompt: string
): Promise<CategorizationChoice | null> {
  // Set up modal content first
  const txPreview = $("#txPreview");
  const suggestWrap = $("#suggestWrap");
  const select = $("#catSelect") as HTMLSelectElement;
  const notesInput = $("#notesInput") as HTMLInputElement;
  const modalTitle = $("#modalTitle");

  // Reset modal title to default
  modalTitle.textContent = "Auto-Categorize";
  modalTitle.style.color = "";

  // Reset Save button state (in case it was disabled from previous error)
  const btnSave = $("#saveBtn") as HTMLButtonElement;
  btnSave.disabled = false;

  // Show transaction information immediately (no template injection)
  renderTransactionCard(txPreview, t);
  suggestWrap.textContent = "";
  populateCategorySelect(select, categories);
  notesInput.value = t.notes ?? "";

  // Open modal with transaction info visible
  openModal();

  // Show loading and get suggestions
  showModalLoading("");

  try {
    const transactionPrompt = buildTransactionPrompt(t);
    const rawSuggestions = await chooseCategoryOptions(
      provider,
      model,
      apiKey,
      systemPrompt,
      transactionPrompt
    );

    // Check if cancelled during API call
    if (cancelled) {
      hideModalLoading();
      closeModal();
      return null;
    }

    const suggestions = validateCategorySuggestions(rawSuggestions, categories);
    hideModalLoading();

    return await promptUserForCategory(t, categories, suggestions);
  } catch (error) {
    // Hide loading overlay and show error in modal
    hideModalLoading();

    const errorMsg = error instanceof Error ? error.message : String(error);

    // Update modal title to show error
    const modalTitle = $("#modalTitle");
    modalTitle.textContent = "❌ AI Error";
    modalTitle.style.color = "var(--color-error)";

    // Replace transaction preview with error message using secure DOM manipulation
    const txPreview = $("#txPreview");

    // Clear existing content
    while (txPreview.firstChild) {
      txPreview.removeChild(txPreview.firstChild);
    }

    // Create error container
    const errorContainer = document.createElement("div");
    errorContainer.style.cssText = `
      background: var(--color-error-bg);
      border: 2px solid var(--color-error);
      border-radius: 0.75rem;
      padding: 1.5rem;
      text-align: center;
      color: var(--color-error);
    `;

    // Create error icon
    const errorIcon = document.createElement("div");
    errorIcon.style.cssText = "font-size: 3rem; margin-bottom: 1rem;";
    errorIcon.textContent = "❌";
    errorContainer.appendChild(errorIcon);

    // Create error title
    const errorTitle = document.createElement("h3");
    errorTitle.style.cssText = "margin: 0 0 1rem 0; color: var(--color-error); font-size: 1.2rem;";
    errorTitle.textContent = "Failed to get AI suggestions";
    errorContainer.appendChild(errorTitle);

    // Create error message box
    const errorMsgBox = document.createElement("div");
    errorMsgBox.style.cssText = `
      background: var(--color-bg-secondary);
      border: 1px solid var(--color-error);
      border-radius: 0.5rem;
      padding: 1rem;
      margin: 1rem 0;
      font-family: ui-monospace, monospace;
      font-size: 0.9rem;
      word-break: break-word;
    `;
    errorMsgBox.textContent = errorMsg; // Safe text content, no HTML injection
    errorContainer.appendChild(errorMsgBox);

    txPreview.appendChild(errorContainer);

    // Clear suggestions area
    const suggestWrap = $("#suggestWrap");
    suggestWrap.textContent = "";

    // Clear category select
    const select = $("#catSelect") as HTMLSelectElement;
    populateCategorySelect(select, categories);

    // Disable Save button since there's no valid category to save
    const btnSave = $("#saveBtn") as HTMLButtonElement;
    btnSave.disabled = true;

    // Log the error as well
    log(`Error getting AI suggestions: ${errorMsg}`, "err");

    // Wait for user to interact with modal (pass empty suggestions to promptUserForCategory)
    return await promptUserForCategory(t, categories, []);
  }
}

async function promptUserForCategory(
  t: LMTransaction,
  categories: LMCategory[],
  suggestions?: CategorySuggestion[]
): Promise<CategorizationChoice | null> {
  const _modal = $("#modal");
  const suggestWrap = $("#suggestWrap");
  const select = $("#catSelect") as HTMLSelectElement;
  const btnSave = $("#saveBtn") as HTMLButtonElement;
  const btnSkip = $("#skipBtn") as HTMLButtonElement;
  const btnCancelModal = $("#cancelBtnModal") as HTMLButtonElement;
  const notesInput = $("#notesInput") as HTMLInputElement;

  // Clear suggestions and populate with new ones
  suggestWrap.textContent = "";
  const plaidMeta = parsePlaidMetadata(t.plaid_metadata);
  const iconUrl = plaidMeta?.personal_finance_category_icon_url || "";
  if (suggestions?.length) {
    for (const s of suggestions) {
      const id = matchCategoryId(s.name, categories);
      const row = document.createElement("div");
      row.className = "sugg";
      row.title = id ? "Click to select this category" : "Category not found in your list";
      row.setAttribute("role", "button");
      row.tabIndex = 0;

      if (iconUrl) {
        const img = document.createElement("img");
        img.className = "suggIcon";
        const src = safeImageSrc(iconUrl);
        if (src) img.src = src;
        img.alt = "PFC icon";
        row.appendChild(img);
      }

      const body = document.createElement("div");
      body.className = "suggBody";
      const nameEl = document.createElement("span");
      nameEl.className = "name";
      nameEl.textContent = s.name;

      const rawConf =
        typeof s.confidence === "number" && Number.isFinite(s.confidence) ? s.confidence : null;
      const norm = rawConf === null ? null : rawConf > 1 ? rawConf / 100 : rawConf;
      if (norm !== null && norm >= 0) {
        const pct = Math.round(Math.max(0, Math.min(1, norm)) * 100);
        const level = pct >= 80 ? "high" : pct >= 50 ? "med" : "low";
        const confEl = document.createElement("span");
        confEl.className = `conf ${level}`;
        confEl.textContent = `${pct}%`;
        confEl.title = `Model confidence: ${pct}%`;
        nameEl.appendChild(confEl);
      }

      const justEl = document.createElement("span");
      justEl.className = "just";
      justEl.textContent = s.justification || "";
      body.appendChild(nameEl);
      body.appendChild(justEl);
      row.appendChild(body);

      const pick = () => {
        if (id) {
          select.value = String(id);
          row.style.outline = "2px solid #3b82f6";
          setTimeout(() => (row.style.outline = ""), 300);
        }
      };
      row.addEventListener("click", pick);
      row.addEventListener("keydown", e => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          pick();
        }
      });

      suggestWrap.appendChild(row);
    }
  }

  // Update select with the top suggestion preselected
  const preId = suggestions?.[0]?.name ? matchCategoryId(suggestions[0].name, categories) : null;
  if (preId) {
    select.value = String(preId);
  }

  // Don't open modal here - it's already open from promptUserForCategoryWithLoading
  // Avoid popping up keyboards on touch devices/small screens
  const isCoarse =
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(pointer: coarse)").matches;
  if (!isCoarse && window.innerWidth > 640) {
    setTimeout(() => select.focus(), 0);
  }
  return new Promise<CategorizationChoice | null>(resolve => {
    const onSave = async () => {
      const val = select.value.trim();
      if (val) {
        showModalLoading("Saving category...");
        resolve({ categoryId: Number(val), notes: notesInput.value.trim() || null });
      } else {
        resolve(null);
      }
      cleanup();
    };
    const onSkip = () => {
      resolve(null);
      cleanup();
    };
    const onCancel = () => {
      cancelled = true;
      resolve(null);
      cleanup();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onCancel();
      }
      if (e.key === "Enter" && e.target !== notesInput) {
        e.preventDefault();
        onSave();
      }
    };

    function cleanup() {
      btnSave.removeEventListener("click", onSave);
      btnSkip.removeEventListener("click", onSkip);
      btnCancelModal.removeEventListener("click", onCancel);
      document.removeEventListener("keydown", onKey);
      // Don't close modal here - let the main loop handle it after saving
    }

    btnSave.addEventListener("click", onSave);
    btnSkip.addEventListener("click", onSkip);
    btnCancelModal.addEventListener("click", onCancel);
    document.addEventListener("keydown", onKey);

    setTimeout(() => select.focus(), 0);
  });
}

/* ---------- App bootstrapping ---------- */
function setDefaultsFromLocalStorage() {
  const lm = localStorage.getItem("lmToken") || "";
  const oa = localStorage.getItem("apiKey") || "";
  ($("#lmToken") as HTMLInputElement).value = lm;
  ($("#openaiKey") as HTMLInputElement).value = oa;

  // Provider/model defaults
  populateProviderSelect();
  const providerSel = $("#provider") as HTMLSelectElement;
  const _modelSel = $("#model") as HTMLSelectElement;
  const savedProv = (localStorage.getItem("llm_provider") as ProviderId) || "openai";
  const savedModel = localStorage.getItem("llm_model") || undefined;

  providerSel.value = savedProv;
  updateKeyPlaceholder(savedProv);
  populateModelSelect(savedProv, savedModel);

  providerSel.addEventListener("change", () => {
    const pid = providerSel.value as ProviderId;
    updateKeyPlaceholder(pid);
    populateModelSelect(pid);
    setupModelSelectHandlers();
  });

  setupModelSelectHandlers();

  // Theme: initialize toggle and bind cycle behavior
  const toggle = document.querySelector("#themeToggle") as HTMLButtonElement | null;
  const savedTheme = (localStorage.getItem("theme") as ThemeMode) || "system";
  applyTheme(savedTheme);
  if (toggle) {
    updateThemeToggleUI(toggle, savedTheme);
    toggle.addEventListener("click", () => {
      const curr = (document.documentElement.getAttribute("data-theme") as ThemeMode) || "system";
      const next = nextTheme(curr);
      applyTheme(next);
      localStorage.setItem("theme", next);
      updateThemeToggleUI(toggle, next);
    });
  }

  const { start, end } = twoMonthsRange();
  const startEl = $("#start") as HTMLInputElement;
  const endEl = $("#end") as HTMLInputElement;
  if (!startEl.value) startEl.value = start;
  if (!endEl.value) endEl.value = end;
}

async function runBulkMode(
  lmToken: string,
  txs: LMTransaction[],
  categories: LMCategory[],
  provider: ProviderId,
  model: string,
  apiKey: string,
  systemPrompt: string
): Promise<void> {
  const batchSize = 25;
  const totalBatches = Math.ceil(txs.length / batchSize);
  let done = 0;

  for (let i = 0; i < txs.length; i += batchSize) {
    if (cancelled) {
      log("Cancelled by user.", "warn");
      break;
    }

    const batch = txs.slice(i, i + batchSize);
    const batchNumber = Math.floor(i / batchSize) + 1;
    log(
      `Getting AI recommendations for batch ${batchNumber}/${totalBatches} (${batch.length} transactions)...`
    );

    const changes = await promptBulkCategoryBatchWithLoading(
      batch,
      categories,
      provider,
      model,
      apiKey,
      systemPrompt,
      batchNumber,
      totalBatches
    );

    if (cancelled || changes === null) {
      log("Cancelled by user.", "warn");
      closeModal();
      break;
    }

    if (!changes.length) {
      log(`Skipped batch ${batchNumber}.`, "warn");
      closeModal();
      done += batch.length;
      setBar((done / txs.length) * 100);
      continue;
    }

    const txById = new Map(batch.map(transaction => [transaction.id, transaction]));
    let updated = 0;
    for (const change of changes) {
      const transaction = txById.get(change.transactionId);
      if (!transaction) continue;
      await updateTransaction(lmToken, transaction.id, change);
      updated += 1;
    }

    log(`Updated ${updated} transactions from batch ${batchNumber}.`, "ok");
    closeModal();
    done += batch.length;
    setBar((done / txs.length) * 100);
  }
}

async function run() {
  $("#log").textContent = "";
  setBar(0);

  const lmToken = ($("#lmToken") as HTMLInputElement).value.trim();
  const apiKey = ($("#openaiKey") as HTMLInputElement).value.trim();
  const provider = ($("#provider") as HTMLSelectElement).value as ProviderId;
  const model = getSelectedModel();
  const start = ($("#start") as HTMLInputElement).value;
  const end = ($("#end") as HTMLInputElement).value;

  // Reset cancel state and enable Cancel button
  cancelled = false;
  const runBtn = $("#runBtn") as HTMLButtonElement;
  const cancelBtn = $("#cancelBtn") as HTMLButtonElement;
  const bulkMode = ($("#bulkMode") as HTMLInputElement).checked;
  const onGlobalCancel = () => {
    if (!cancelled) {
      cancelled = true;
      log("Cancelling…", "warn");
      closeModal();
    }
  };
  cancelBtn.disabled = false;
  cancelBtn.addEventListener("click", onGlobalCancel, { once: true });

  if (!lmToken) {
    log("Missing Lunch Money token.", "err");
    cancelBtn.disabled = true;
    return;
  }
  if (!apiKey) {
    log("Missing model API key.", "err");
    cancelBtn.disabled = true;
    return;
  }
  if (!model) {
    log("Please select a model or enter a custom model name.", "err");
    cancelBtn.disabled = true;
    return;
  }

  localStorage.setItem("lmToken", lmToken);
  localStorage.setItem("apiKey", apiKey);
  localStorage.setItem("llm_provider", provider);
  localStorage.setItem("llm_model", model);

  // Also save custom model input value if used
  const customInput = $("#customModel") as HTMLInputElement;
  if (customInput.value.trim()) {
    localStorage.setItem("custom_model", customInput.value.trim());
  }

  try {
    log("Fetching categories...");
    const categories = await getCategories(lmToken);
    if (!categories.length) {
      log("No categories found.", "err");
      return;
    }
    log(`Found ${categories.length} active categories.`, "ok");

    log("Fetching account names...");
    const accountLookup = await getAccountNameLookup(lmToken);

    log("Fetching uncategorized transactions from " + start + " to " + end + "...");
    const txs = attachAccountNames(await getTransactions(lmToken, start, end), accountLookup);
    if (!txs.length) {
      log("No uncategorized transactions found in the selected range.", "warn");
      return;
    }
    log(`Found ${txs.length} uncategorized transactions.`);

    // Build system prompt once for all transactions
    const systemPrompt = buildSystemPrompt(categories);
    if (bulkMode) {
      await runBulkMode(lmToken, txs, categories, provider, model, apiKey, systemPrompt);
      return;
    }

    let done = 0;
    for (const t of txs) {
      if (cancelled) {
        log("Cancelled by user.", "warn");
        break;
      }
      const plaidMeta = parsePlaidMetadata(t.plaid_metadata);
      const currencyCode = t.currency ?? plaidMeta?.iso_currency_code ?? "USD";
      const title = `${t.date} • ${t.payee ?? "Unknown"} • ${formatAmountText(t.amount, currencyCode)}`;
      try {
        log(`Suggesting category for: ${title}`);
        if (cancelled) {
          log("Cancelled by user.", "warn");
          break;
        }

        // Open modal first, then show loading while getting suggestions
        const choice = await promptUserForCategoryWithLoading(
          t,
          categories,
          provider,
          model,
          apiKey,
          systemPrompt
        );
        if (cancelled) {
          log("Cancelled by user.", "warn");
          closeModal(); // Ensure modal is closed when cancelled
          break;
        }
        if (!choice) {
          log(`Skipped: ${title}`, "warn");
          closeModal(); // Close modal when transaction is skipped
          done++;
          setBar((done / txs.length) * 100);
          continue;
        }

        try {
          await updateTransaction(lmToken, t.id, choice);
          const catName =
            categories.find(c => c.id === choice.categoryId)?.name ?? String(choice.categoryId);
          log(`Updated ${title} -> ${catName}`, "ok");
        } finally {
          hideModalLoading();
          closeModal();
        }
      } catch (e: unknown) {
        log(`Error on ${title}: ${e instanceof Error ? e.message : String(e)}`, "err");
      } finally {
        done++;
        setBar((done / txs.length) * 100);
      }
    }

    if (!cancelled) log("Finished.");
  } catch (e: unknown) {
    log(`Fatal error: ${e instanceof Error ? e.message : String(e)}`, "err");
  } finally {
    // Restore buttons
    cancelBtn.disabled = true;
    // Ensure we can cancel again in the next run
    cancelBtn.replaceWith(cancelBtn.cloneNode(true) as HTMLButtonElement);
    // Rebind run button disabled state like before
    runBtn.disabled = false;
  }
}

function main() {
  // Attach safe fallback for the brand logo without inline handlers
  const logo = document.getElementById("brandLogo") as HTMLImageElement | null;
  if (logo) {
    logo.addEventListener("error", () => {
      logo.src = "/logo.png";
    });
  }

  setDefaultsFromLocalStorage();
  setupPasswordToggles();
  $("#runBtn").addEventListener("click", async e => {
    const btn = e.currentTarget as HTMLButtonElement;
    btn.disabled = true;
    try {
      await run();
    } finally {
      // run() handles reenabling; keep here as safety
      btn.disabled = false;
    }
  });
}

main();
