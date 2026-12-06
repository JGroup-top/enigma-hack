import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import TopUpSheet from './TopUpSheet';
import { createPaymentLink, getPaymentStatus, getProfile } from '../stand';

jest.mock('../stand', () => ({
  createPaymentLink: jest.fn(),
  getPaymentStatus: jest.fn(),
  getProfile: jest.fn(),
  withToken: (url) => url,
}));

let container;
let root;
let onDone;

beforeEach(async () => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  jest.resetAllMocks();
  getProfile.mockResolvedValue({ payment_limit: { limit_rub: 15000, left_rub: 15000 } });
  createPaymentLink.mockResolvedValue({ payment_id: 'p-1', amount_rub: 193.01, url: 'https://example.invalid/pay/p-1' });
  container = document.createElement('div');
  document.body.appendChild(container);
  root = createRoot(container);
  onDone = jest.fn();
  await act(async () => root.render(<TopUpSheet amount={193.01} onDone={onDone} onClose={jest.fn()} />));
  await click('Продолжить');
  expect(createPaymentLink).toHaveBeenCalledWith(193.01);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
});

async function click(label) {
  const button = [...container.querySelectorAll('button')].find((item) => item.textContent === label);
  await act(async () => button.click());
}

test('pending waits; only paid triggers completion', async () => {
  getPaymentStatus.mockResolvedValueOnce({ status: 'pending' }).mockResolvedValueOnce({ status: 'paid' });
  await click('Проверить оплату');
  expect(getPaymentStatus).toHaveBeenCalledWith('p-1');
  expect(onDone).not.toHaveBeenCalled();
  expect(container.textContent).toContain('Стенд пока не подтвердил оплату');
  await click('Проверить оплату');
  expect(onDone).toHaveBeenCalledTimes(1);
});

test('expired link is cleared and can be recreated for the same amount', async () => {
  getPaymentStatus.mockResolvedValue({ status: 'expired' });
  await click('Проверить оплату');
  expect(onDone).not.toHaveBeenCalled();
  expect(container.querySelector('a')).toBeNull();
  expect(container.textContent).toContain('Срок ссылки истёк');
  await click('Продолжить');
  expect(createPaymentLink).toHaveBeenLastCalledWith(193.01);
  expect(createPaymentLink).toHaveBeenCalledTimes(2);
});

test('failed status check does not finish or invalidate the link', async () => {
  getPaymentStatus.mockRejectedValue(new Error('Стенд недоступен'));
  await click('Проверить оплату');
  expect(onDone).not.toHaveBeenCalled();
  expect(container.querySelector('a')).not.toBeNull();
  expect(container.textContent).toContain('Стенд недоступен');
});


test('an arbitrary preset is not charged and the current limit blocks link creation', async () => {
  getProfile.mockResolvedValue({ payment_limit: { limit_rub: 15000, left_rub: 149.99 } });
  createPaymentLink.mockClear();
  await act(async () => root.render(<TopUpSheet key="a-2" amount={150} onDone={onDone} onClose={jest.fn()} />));
  expect(container.querySelector('input').value).toBe('150');
  expect(container.textContent).toContain('149,99');
  const submit = [...container.querySelectorAll('button')].find((item) => item.textContent === 'Продолжить');
  expect(submit.disabled).toBe(true);
  await click('Продолжить');
  expect(createPaymentLink).not.toHaveBeenCalled();
});
