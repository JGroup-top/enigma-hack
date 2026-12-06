import React, { useState, useEffect, useCallback, useRef } from 'react';
import StatusBar from './components/StatusBar';
import TabBar from './components/TabBar';
import AccountMenu from './components/AccountMenu';
import TopUpSheet from './components/TopUpSheet';
import HomeScreen from './screens/HomeScreen';
import SupportScreen from './screens/SupportScreen';
import ChatScreen from './screens/ChatScreen';
import LoginScreen from './screens/LoginScreen';
import { getSession, getProfile, getToken } from './stand';
import { proactiveHint } from './agent';
import { historyKey } from './chatHistory';

// Макет приложения Мотива: Главная (данные со стенда), Поддержка, чат с агентом.
export default function App() {
  const [authed, setAuthed] = useState(() => !!getSession());
  const [screen, setScreen] = useState(() => getSession() && window.history.state?.screen === 'chat' ? 'chat' : 'home');
  const [prev, setPrev] = useState(() => window.history.state?.from === 'support' ? 'support' : 'home');
  const accountEpoch = useRef(0);
  const [seed, setSeed] = useState(null);
  const [profile, setProfile] = useState(null);
  const [profileError, setProfileError] = useState('');
  const [hint, setHint] = useState(null);
  const [menu, setMenu] = useState(false);
  const [topUp, setTopUp] = useState(false);

  const loadProfile = useCallback(() => {
    const epoch = accountEpoch.current;
    setProfileError('');
    return getProfile()
      .then((p) => {
        if (epoch !== accountEpoch.current) return null;
        setProfile(p);
        return p;
      })
      .catch((e) => {
        if (epoch !== accountEpoch.current) return null;
        if (e.status === 401) {
          accountEpoch.current += 1;
          setProfile(null);
          setAuthed(false);
          return null;
        }
        setProfileError(e.message);
        return null;
      });
  }, []);

  useEffect(() => {
    if (!authed) return;
    setProfile(null);
    setHint(null);
    const epoch = accountEpoch.current;
    loadProfile().then((p) => {
      if (p) proactiveHint({ profile: p, token: getToken() }).then((result) => {
        if (epoch === accountEpoch.current) setHint(result);
      }).catch(() => {});
    });
  }, [authed, loadProfile]);

  // Вернулись со страницы оплаты (или из «телефона абонента») — подтягиваем свежий профиль.
  useEffect(() => {
    if (!authed) return undefined;
    const onVisible = () => { if (document.visibilityState === 'visible') loadProfile(); };
    document.addEventListener('visibilitychange', onVisible);
    window.addEventListener('focus', onVisible);
    return () => { document.removeEventListener('visibilitychange', onVisible); window.removeEventListener('focus', onVisible); };
  }, [authed, loadProfile]);

  const goChat = (text = null, from = 'home') => { setSeed(text); setPrev(from); setScreen('chat'); };
  const logout = () => {
    accountEpoch.current += 1;
    setAuthed(false); setProfile(null); setSeed(null); setScreen('home');
    window.history.replaceState({ screen: 'home' }, '');
  };
  const leaveChat = () => {
    window.history.replaceState({ screen: prev }, '');
    setScreen(prev);
  };
  const chatHistoryKey = historyKey(profile?.owner?.msisdn);

  useEffect(() => {
    if (screen !== 'chat') return undefined;
    if (window.history.state?.screen !== 'chat') window.history.pushState({ screen, from: prev }, '');
    const onPop = () => setScreen(prev);
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, [screen, prev]);

  return (
    <div className="stage">
      <div className="frame">
        <div className="screen">
          <StatusBar />
          {!authed && <LoginScreen onLogin={() => { setScreen('home'); setAuthed(true); }} />}

          {authed && screen === 'home' && (
            <>
              <HomeScreen profile={profile} error={profileError} hint={hint}
                onHint={(h) => goChat(h.message || null, 'home')} onOpenMenu={() => setMenu(true)}
                onTopUp={() => setTopUp(true)} />
              <TabBar active="home" onNavigate={setScreen} />
            </>
          )}
          {authed && screen === 'support' && (
            <>
              <SupportScreen onOpenChat={() => goChat(null, 'support')} />
              <TabBar active="support" onNavigate={setScreen} />
            </>
          )}
          {authed && screen === 'chat' && ((profile || profileError) ? (
            <ChatScreen key={chatHistoryKey || 'ephemeral'} storageKey={chatHistoryKey} seed={seed}
              onConsumeSeed={() => setSeed(null)} onBack={leaveChat} onProfileChanged={loadProfile} />
          ) : <div className="screen-body"><div className="typing"><span /><span /><span /></div></div>)}
          {topUp && <TopUpSheet onClose={() => setTopUp(false)} onDone={() => { setTopUp(false); loadProfile(); }} />}
          {menu && <AccountMenu onClose={() => setMenu(false)} onChanged={loadProfile} onLogout={() => { setMenu(false); logout(); }} />}
        </div>
      </div>
    </div>
  );
}
