import React, { useEffect, useState } from 'react';
import { getProfile, createPaymentLink, getPaymentStatus, withToken } from '../stand';

const MAX_TOPUP = 15000;
const PRESETS = [100, 300, 500, 1000];
const money = (x) => Number(x).toLocaleString('ru-RU', { minimumFractionDigits: 0, maximumFractionDigits: 2 });

// Пополнение баланса: сумма → ссылка на оплату → оплачивает человек на странице оплаты → баланс обновляется.
// Приложение само запрашивает ссылку (POST /payment/link); агент может прислать такую же кнопку { kind: 'topup', amount }.
// Суммарный лимит пополнения на аккаунт задаёт стенд (payment_limit в профиле).
export default function TopUpSheet({ amount: initial, onDone, onClose }) {
  const [amount, setAmount] = useState(initial ? String(initial).replace('.', ',') : '');
  const [limit, setLimit] = useState(null);
  const [link, setLink] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => { getProfile().then((p) => setLimit(p.payment_limit)).catch(() => {}); }, []);

  const value = Number(String(amount).replace(',', '.'));
  const available = limit?.left_rub == null ? MAX_TOPUP : Math.min(MAX_TOPUP, Number(limit.left_rub));
  const valid = /^\d+(?:[.,]\d{1,2})?$/.test(amount) && Number.isFinite(value) && value >= 1 && value <= available;
  const amountError = amount && !valid
    ? available < 1 ? 'Лимит пополнения исчерпан.'
      : `Введите сумму от 1 до ${money(available)} ₽, не больше двух знаков после запятой.`
    : '';

  const create = async () => {
    if (!valid || busy) return;
    setError('');
    setBusy(true);
    try {
      setLink(await createPaymentLink(Math.round(value * 100) / 100));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const verify = async () => {
    setError('');
    setBusy(true);
    try {
      const payment = await getPaymentStatus(link.payment_id);
      if (payment?.status === 'paid') {
        onDone(link);
      } else if (payment?.status === 'expired') {
        setLink(null);
        setError('Срок ссылки истёк. Создайте новую ссылку.');
      } else if (payment?.status === 'pending') {
        setError('Стенд пока не подтвердил оплату. Повторите проверку позже.');
      } else {
        setError('Не удалось определить статус платежа. Повторите проверку позже.');
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="sheet-backdrop" onClick={onClose}>
      <div className="sheet" onClick={(e) => e.stopPropagation()}>
        {!link ? (
          <>
            <div className="sheet-tt">Пополнить баланс</div>
            <div className="presets">
              {PRESETS.map((p) => (
                <button key={p} type="button" className="btn-ghost" disabled={p > available} onClick={() => setAmount(String(p))}>{p} ₽</button>
              ))}
            </div>
            <input className="code-input" style={{ letterSpacing: 0 }} value={amount} autoFocus inputMode="decimal"
              placeholder="Сумма, ₽" onChange={(e) => setAmount(e.target.value.replace(/[\s\u00a0\u202f]/g, ''))}
              onKeyDown={(e) => e.key === 'Enter' && valid && !busy && create()} />
            {limit && (
              <div className="sheet-note">
                Лимит пополнения на аккаунт — {money(limit.limit_rub)} ₽, осталось {money(limit.left_rub)} ₽.
              </div>
            )}
            {(error || amountError) && <div className="form-err">{error || amountError}</div>}
            <div className="sheet-btns">
              <button className="btn-fill" disabled={!valid || busy} onClick={create}>
                {busy ? 'Готовим ссылку…' : 'Продолжить'}
              </button>
              <button className="btn-ghost" onClick={onClose}>Отмена</button>
            </div>
          </>
        ) : (
          <>
            <div className="sheet-tt">Оплата {money(link.amount_rub)} ₽</div>
            <div className="sheet-note">
              Откройте страницу оплаты и нажмите «Оплатить». Это делает человек, не агент. Потом вернитесь сюда.
            </div>
            <a className="btn-fill btn-block" style={{ textAlign: 'center', textDecoration: 'none' }}
              href={withToken(link.url)} target="_blank" rel="noopener noreferrer">Перейти к оплате</a>
            {error && <div className="form-err">{error}</div>}
            <div className="sheet-btns">
              <button className="btn-ghost" style={{ flex: 1 }} disabled={busy} onClick={verify}>
                {busy ? 'Проверяем оплату…' : 'Проверить оплату'}
              </button>
              <button className="btn-ghost" onClick={onClose}>Закрыть</button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
