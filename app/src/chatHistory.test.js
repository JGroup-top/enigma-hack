import { appendChatMessage, clearChatHistory, HISTORY_LIMIT, historyKey, readChatHistory } from './chatHistory';

const one = historyKey('9000000001');
const two = historyKey('+79000000002');
const message = (id, text) => ({ id: String(id), text, role: 'user', time: '10:00' });

beforeEach(() => localStorage.clear());

test('restores by normalized subscriber and never reads a different subscriber', () => {
  expect(historyKey('89000000001')).toBe(one);
  expect(historyKey('+79000000001')).toBe(one);
  expect(historyKey('not-a-subscriber')).toBeNull();
  appendChatMessage(one, '', message(1, 'Баланс?'));
  appendChatMessage(two, '', message(2, 'Какой тариф?'));
  expect(readChatHistory(one).messages).toEqual([message(1, 'Баланс?')]);
  expect(readChatHistory(two).messages).toEqual([message(2, 'Какой тариф?')]);
  expect(readChatHistory(null).messages).toEqual([]);
});

test('excludes progress, transient errors, credentials and historical buttons', () => {
  appendChatMessage(one, '', { ...message(1, 'Проверяю'), steps: ['Подождите'] });
  appendChatMessage(one, '', { ...message(2, 'Ошибка'), error: true });
  appendChatMessage(one, '', { ...message(3, 'Пароль: supersecret; код из SMS: 123456; https://example.test/pay#token=secret'),
    buttons: [{ kind: 'service', service_id: 123 }], token: 'another secret' });
  appendChatMessage(one, '', message(4, '654321'));
  const raw = localStorage.getItem(one);
  expect(raw).not.toMatch(/Проверяю|Ошибка|supersecret|123456|654321|example\.test|another secret|buttons/);
  expect(readChatHistory(one).messages).toHaveLength(2);
});

test('bounds history and a delayed write from another tab cannot restore cleared messages', () => {
  for (let i = 0; i < HISTORY_LIMIT + 10; i += 1) appendChatMessage(one, '', message(i, `Сообщение ${i}`));
  expect(readChatHistory(one).messages).toHaveLength(HISTORY_LIMIT);
  expect(readChatHistory(one).messages[0].id).toBe('10');
  expect(clearChatHistory(one, 'cleared')).toBe(true);
  expect(appendChatMessage(one, '', message(100, 'Поздний ответ'))).toBe(false);
  expect(readChatHistory(one)).toEqual({ generation: 'cleared', messages: [] });
  expect(appendChatMessage(one, 'cleared', message(101, 'Новый вопрос'))).toBe(true);
});

test('corrupt or unavailable storage does not prevent chatting', () => {
  localStorage.setItem(one, 'corrupt');
  expect(readChatHistory(one).messages).toEqual([]);
  const blocked = { getItem() { throw new Error('blocked'); }, setItem() { throw new Error('blocked'); } };
  expect(readChatHistory(one, blocked).messages).toEqual([]);
  expect(appendChatMessage(one, '', message(1, 'Привет'), blocked)).toBe(false);
});
