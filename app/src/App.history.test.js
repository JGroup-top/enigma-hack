import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import { getProfile, getSession, logout } from './stand';
import { proactiveHint, runAgent } from './agent';

jest.mock('./stand', () => ({
  getProfile: jest.fn(), getSession: jest.fn(), getToken: jest.fn(), logout: jest.fn(),
}));
jest.mock('./agent', () => ({ proactiveHint: jest.fn(), runAgent: jest.fn() }));

let root, container, number;

beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  number = '9000000001';
  localStorage.clear();
  window.history.replaceState(null, '');
  getSession.mockImplementation(() => number ? { msisdn: number } : null);
  getProfile.mockImplementation(async () => ({ owner: { msisdn: number }, billing: {} }));
  logout.mockImplementation(() => { number = null; });
  proactiveHint.mockResolvedValue(null);
  runAgent.mockReset();
  runAgent.mockImplementation(async function* () {
    yield { type: 'status', label: 'Промежуточный статус' };
    yield { type: 'message', text: 'Тестовый ответ', buttons: [{ kind: 'reply', label: 'Проверить ещё' }] };
  });
  container = document.body.appendChild(document.createElement('div'));
});

afterEach(async () => {
  if (root) await act(async () => root.unmount());
  root = null;
  container.remove();
});

async function mount() {
  root = createRoot(container);
  await act(async () => root.render(<App />));
}

async function remount() {
  await act(async () => root.unmount());
  await mount();
}

async function click(label) {
  const button = [...container.querySelectorAll('button')].find((item) =>
    item.textContent.trim() === label || item.getAttribute('aria-label') === label);
  expect(button).toBeDefined();
  await act(async () => button.click());
}

async function openChat() {
  await click('Поддержка');
  const chat = [...container.querySelectorAll('.row-tt')].find((item) => item.textContent === 'Чат с ассистентом');
  expect(chat).toBeDefined();
  await act(async () => chat.click());
}

test('reopens the chat after reload, keeps its context, and clears history across remounts', async () => {
  await mount();
  await openChat();
  await click('Почему списались деньги?');
  expect(container.textContent).toContain('Тестовый ответ');
  expect(container.textContent).toContain('Промежуточный статус');

  await remount();
  expect(container.textContent).toContain('Тестовый ответ');
  expect(container.textContent).not.toContain('Промежуточный статус');
  expect(container.textContent).not.toContain('Проверить ещё');

  const input = container.querySelector('[placeholder="Задайте свой вопрос"]');
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(input, 'А когда?');
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await click('Отправить');
  expect(runAgent).toHaveBeenLastCalledWith(expect.objectContaining({
    message: 'А когда?',
    history: [{ role: 'user', content: 'Почему списались деньги?' }, { role: 'assistant', content: 'Тестовый ответ' }],
  }));

  await click('Очистить');
  await remount();
  expect(container.textContent).not.toContain('Тестовый ответ');
});

test('a different subscriber never sees the previous subscriber’s history', async () => {
  await mount();
  await openChat();
  await click('Почему списались деньги?');
  expect(container.textContent).toContain('Тестовый ответ');
  number = '9000000002';
  await remount();
  expect(container.textContent).not.toContain('Тестовый ответ');
  number = '9000000001';
  await remount();
  expect(container.textContent).toContain('Тестовый ответ');
});

test('a new tab after login can reopen the same transcript', async () => {
  await mount();
  await openChat();
  await click('Почему списались деньги?');
  window.history.replaceState(null, '');
  await remount();
  expect(container.textContent).not.toContain('Тестовый ответ');
  await openChat();
  expect(container.textContent).toContain('Тестовый ответ');
});
