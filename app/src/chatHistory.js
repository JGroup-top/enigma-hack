const PREFIX = 'motiv.chat.v1:';
export const HISTORY_LIMIT = 80;
const MAX_TEXT = 4000;

export function historyKey(msisdn) {
  const match = String(msisdn ?? '').match(/^(?:\+7|7|8)?(\d{10})$/);
  return match ? PREFIX + match[1] : null;
}

function safeText(value) {
  return String(value ?? '')
    .replace(/\bhttps?:\/\/[^\s<>()]*[?#][^\s<>()]*/gi, '[ссылка скрыта]')
    .replace(/\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b/g, '[токен скрыт]')
    .replace(/\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+\/-]+=*/gi, '[данные входа скрыты]')
    .replace(/((?:пароль|password|access_token|refresh_token|client_secret|verify_code)\s*[:=]\s*)[^\s,;]+/gi, '$1[скрыто]')
    .replace(/((?:sms[- ]?код|код (?:из )?[сs][мm][сs])\s*[:=]?\s*)\d{4,8}\b/gi, '$1[скрыто]')
    .replace(/^\s*\d{6}\s*$/, '[код скрыт]')
    .slice(0, MAX_TEXT);
}

// Do not restore old service/payment/handoff buttons, links with credentials,
// details of transient errors, or internal streaming progress.
function safeMessage(message) {
  if (!message || message.steps || message.error || !['user', 'assistant'].includes(message.role)) return null;
  if (typeof message.id !== 'string' || typeof message.time !== 'string') return null;
  const { id, role, time, system, card, text } = message;
  const out = { id: id.slice(0, 100), role, time: time.slice(0, 20) };
  if (system) out.system = true;
  if (text) out.text = safeText(text);
  if (card && Array.isArray(card.rows)) {
    out.card = {
      title: safeText(card.title).slice(0, 300),
      rows: card.rows.slice(0, 15).map((row) => ({ label: safeText(row?.label).slice(0, 300), value: safeText(row?.value).slice(0, 300) })),
    };
  }
  return out.text || out.card ? out : null;
}

const empty = () => ({ generation: '', messages: [] });

export function readChatHistory(key, storage) {
  if (!key) return empty();
  try {
    const data = JSON.parse((storage ?? window.localStorage).getItem(key));
    if (typeof data?.generation !== 'string' || !Array.isArray(data.messages)) return empty();
    return { generation: data.generation, messages: data.messages.slice(-HISTORY_LIMIT).map(safeMessage).filter(Boolean) };
  } catch {
    return empty();
  }
}

function write(key, data, storage) {
  if (!key) return false;
  try {
    (storage ?? window.localStorage).setItem(key, JSON.stringify(data));
    return true;
  } catch {
    return false;
  }
}

export function appendChatMessage(key, generation, message, storage) {
  const clean = safeMessage(message);
  if (!clean || !key) return false;
  const current = readChatHistory(key, storage);
  if (current.generation !== generation) return false;
  const messages = [...current.messages.filter((m) => m.id !== clean.id), clean].slice(-HISTORY_LIMIT);
  return write(key, { generation, messages }, storage);
}

export function clearChatHistory(key, generation, storage) {
  return write(key, { generation, messages: [] }, storage);
}
