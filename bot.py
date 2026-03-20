"""
============================================================
  AI Trading Bot - Indian Stock Market (Upstox)
  Technical + News + Fear & Greed
  Supports: Bank Nifty, Nifty 50, Top Stocks
============================================================
"""

import os
import time
import logging
import requests
import pandas as pd
import numpy as np
from datetime import datetime, date
import pyotp
import ta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import warnings
warnings.filterwarnings("ignore")

import upstox_client
from upstox_client.rest import ApiException

from config import CONFIG

# ── Logging ───────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("bot.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ── Market Hours Check ────────────────────────────────────
def is_market_open():
    now = datetime.now()
    if now.weekday() >= 5:  # Saturday/Sunday
        return False
    market_open  = now.replace(hour=9,  minute=15, second=0)
    market_close = now.replace(hour=15, minute=30, second=0)
    return market_open <= now <= market_close


# ── Upstox Authentication ─────────────────────────────────
def get_access_token():
    api_key    = os.getenv("UPSTOX_API_KEY",    CONFIG["api_key"])
    api_secret = os.getenv("UPSTOX_API_SECRET", CONFIG["api_secret"])
    redirect   = CONFIG["redirect_uri"]
    totp_key   = os.getenv("UPSTOX_TOTP_KEY",   CONFIG["totp_key"])

    # Step 1 - Generate TOTP
    totp  = pyotp.TOTP(totp_key)
    otp   = totp.now()

    # Step 2 - Login
    login_url = "https://api.upstox.com/v2/login/authorization/dialog"
    params    = {"client_id": api_key, "redirect_uri": redirect, "response_type": "code"}

    # Step 3 - Get authorization code
    auth_url  = f"https://api-v2.upstox.com/login/authorization/token"
    auth_data = {
        "code":          CONFIG["auth_code"],
        "client_id":     api_key,
        "client_secret": api_secret,
        "redirect_uri":  redirect,
        "grant_type":    "authorization_code"
    }

    res = requests.post(auth_url, data=auth_data)
    token = res.json().get("access_token")
    if not token:
        raise Exception(f"Auth failed: {res.json()}")

    log.info("[AUTH] Successfully authenticated with Upstox!")
    return token


def get_upstox_client(token):
    configuration = upstox_client.Configuration()
    configuration.access_token = token
    return upstox_client.ApiClient(configuration)


# ── Fetch Market Data ─────────────────────────────────────
def fetch_ohlcv(api_client, instrument_key, interval="30minute", days=90):
    try:
        history_api = upstox_client.HistoryApi(api_client)
        to_date     = date.today().strftime("%Y-%m-%d")
        from_date   = (date.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")

        data = history_api.get_historical_candle_data1(
            instrument_key, interval, to_date, from_date, "v2"
        )

        candles = data.data.candles
        df = pd.DataFrame(candles, columns=["timestamp","open","high","low","close","volume","oi"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        for col in ["open","high","low","close","volume"]:
            df[col] = df[col].astype(float)
        df.sort_index(inplace=True)
        log.info(f"[DATA] Fetched {len(df)} candles for {instrument_key}")
        return df

    except Exception as e:
        log.error(f"[ERROR] Fetch failed: {e}")
        return None


# ── Technical Indicators ──────────────────────────────────
def add_features(df):
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

    df["ema_9"]       = ta.trend.EMAIndicator(c, 9).ema_indicator()
    df["ema_21"]      = ta.trend.EMAIndicator(c, 21).ema_indicator()
    df["ema_50"]      = ta.trend.EMAIndicator(c, 50).ema_indicator()
    macd              = ta.trend.MACD(c)
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"]   = macd.macd_diff()
    df["adx"]         = ta.trend.ADXIndicator(h, l, c).adx()
    df["rsi"]         = ta.momentum.RSIIndicator(c, 14).rsi()
    df["stoch_k"]     = ta.momentum.StochasticOscillator(h, l, c).stoch()
    df["cci"]         = ta.trend.CCIIndicator(h, l, c).cci()
    df["roc"]         = ta.momentum.ROCIndicator(c, 10).roc()
    bb                = ta.volatility.BollingerBands(c)
    df["bb_upper"]    = bb.bollinger_hband()
    df["bb_lower"]    = bb.bollinger_lband()
    df["bb_width"]    = bb.bollinger_wband()
    df["bb_pct"]      = bb.bollinger_pband()
    df["atr"]         = ta.volatility.AverageTrueRange(h, l, c).average_true_range()
    df["obv"]         = ta.volume.OnBalanceVolumeIndicator(c, v).on_balance_volume()
    df["returns_1"]   = c.pct_change(1)
    df["returns_3"]   = c.pct_change(3)
    df["hl_ratio"]    = (h - l) / c
    df["oc_ratio"]    = (c - df["open"]) / df["open"]
    df.dropna(inplace=True)
    return df


FEATURES = [
    "ema_9","ema_21","ema_50","macd","macd_signal","macd_diff","adx",
    "rsi","stoch_k","cci","roc","bb_upper","bb_lower","bb_width",
    "bb_pct","atr","obv","returns_1","returns_3","hl_ratio","oc_ratio"
]


# ── AI Model ──────────────────────────────────────────────
def train_model(df, path="model.pkl"):
    log.info("[AI] Training model...")
    df["target"] = (df["close"].shift(-3) / df["close"] - 1 > 0.003).astype(int)
    df = df.dropna()
    X  = df[FEATURES]
    y  = df["target"]
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    Xt, Xv, yt, yv = train_test_split(Xs, y, test_size=0.2, shuffle=False)
    m  = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")
    m.fit(Xt, yt)
    acc = m.score(Xv, yv)
    log.info(f"[AI] Accuracy: {acc:.2%}")
    joblib.dump({"model": m, "scaler": sc}, path)
    return m, sc


def load_model(path="model.pkl"):
    d = joblib.load(path)
    return d["model"], d["scaler"]


def tech_signal(df, model, scaler, threshold=0.58):
    latest = df[FEATURES].iloc[-1:]
    scaled = scaler.transform(latest)
    prob   = model.predict_proba(scaled)[0]
    buy_p, sell_p = prob[1], prob[0]
    log.info(f"[TECH] BUY: {buy_p:.2%} | SELL: {sell_p:.2%}")
    if buy_p  >= threshold: return "BUY",  buy_p
    if sell_p >= threshold: return "SELL", sell_p
    return "HOLD", max(buy_p, sell_p)


# ── Fear & Greed ──────────────────────────────────────────
def get_fear_greed():
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=10)
        d = r.json()["data"][0]
        score = int(d["value"])
        label = d["value_classification"]
        log.info(f"[F&G] Score: {score} ({label})")
        if score <= 25:   return "BUY",  score
        elif score <= 45: return "BUY",  score
        elif score <= 55: return "HOLD", score
        elif score <= 75: return "SELL", score
        else:             return "SELL", score
    except:
        return "HOLD", 50


# ── Indian News Sentiment ─────────────────────────────────
def get_india_news(symbol):
    try:
        # Search for Indian stock news
        clean = symbol.replace("-EQ","").replace("NSE_EQ|","")
        url   = f"https://min-api.cryptocompare.com/data/v2/news/?categories={clean},India,NSE,BSE&limit=10"
        r     = requests.get(url, timeout=10)
        arts  = r.json().get("Data", [])

        pos_words = ["surge","rally","bull","gain","rise","high","record","growth",
                     "profit","buy","upgrade","positive","boost","strong","up"]
        neg_words = ["crash","drop","bear","loss","fall","low","hack","ban","sell",
                     "fear","decline","negative","warning","risk","weak","down"]

        pos = neg = 0
        for a in arts[:10]:
            text = (a.get("title","") + " " + a.get("body","")[:200]).lower()
            pos += sum(1 for w in pos_words if w in text)
            neg += sum(1 for w in neg_words if w in text)

        total = pos + neg
        score = (pos - neg) / total * 100 if total > 0 else 0
        sent  = "POSITIVE" if score > 20 else "NEGATIVE" if score < -20 else "NEUTRAL"
        log.info(f"[NEWS] {clean}: {sent} (score: {score:.1f})")

        if sent == "POSITIVE": return "BUY",  score
        if sent == "NEGATIVE": return "SELL", score
        return "HOLD", score

    except Exception as e:
        log.warning(f"[NEWS] Failed: {e}")
        return "HOLD", 0


# ── Combined Signal ───────────────────────────────────────
def combined_signal(tech_sig, tech_conf, fg_sig, news_sig):
    def s2n(sig):
        return 1 if sig=="BUY" else -1 if sig=="SELL" else 0

    score = s2n(tech_sig)*tech_conf*0.50 + s2n(fg_sig)*0.30 + s2n(news_sig)*0.20
    log.info(f"[COMBINED] Tech:{tech_sig} | F&G:{fg_sig} | News:{news_sig} | Score:{score:.3f}")

    if score >=  0.25: return "BUY",  score
    if score <= -0.25: return "SELL", abs(score)
    return "HOLD", abs(score)


# ── Trade Execution ───────────────────────────────────────
class TradeManager:
    def __init__(self, api_client):
        self.api_client  = api_client
        self.positions   = {}
        self.daily_trades = 0
        self.daily_pnl    = 0.0
        self.trade_log    = []

    def get_ltp(self, instrument_key):
        try:
            mkt_api = upstox_client.MarketQuoteApi(self.api_client)
            data    = mkt_api.get_full_market_quote([instrument_key], "v2")
            ltp     = data.data[instrument_key].last_price
            return float(ltp)
        except:
            return None

    def buy(self, instrument_key, quantity):
        if instrument_key in self.positions:
            log.info(f"[SKIP] Already holding {instrument_key}")
            return False
        if self.daily_trades >= CONFIG["max_trades_per_day"]:
            log.warning("[LIMIT] Max daily trades reached")
            return False
        try:
            order_api = upstox_client.OrderApi(self.api_client)
            order     = upstox_client.PlaceOrderRequest(
                quantity        = quantity,
                product         = "D",
                validity        = "DAY",
                price           = 0,
                tag             = "AI_BOT",
                instrument_token = instrument_key,
                order_type      = "MARKET",
                transaction_type = "BUY",
                disclosed_quantity = 0,
                trigger_price   = 0,
                is_amo          = False
            )
            res   = order_api.place_order(order, "v2")
            ltp   = self.get_ltp(instrument_key)
            self.positions[instrument_key] = {"price": ltp, "qty": quantity}
            self.daily_trades += 1
            log.info(f"[BUY] {instrument_key} x{quantity} @ Rs.{ltp}")
            self._log("BUY", instrument_key, quantity, ltp)
            return True
        except ApiException as e:
            log.error(f"[ERROR] BUY failed: {e}")
            return False

    def sell(self, instrument_key, quantity):
        if instrument_key not in self.positions:
            log.info(f"[SKIP] Not holding {instrument_key}")
            return False
        try:
            order_api = upstox_client.OrderApi(self.api_client)
            order     = upstox_client.PlaceOrderRequest(
                quantity         = quantity,
                product          = "D",
                validity         = "DAY",
                price            = 0,
                tag              = "AI_BOT",
                instrument_token = instrument_key,
                order_type       = "MARKET",
                transaction_type = "SELL",
                disclosed_quantity = 0,
                trigger_price    = 0,
                is_amo           = False
            )
            order_api.place_order(order, "v2")
            exit_price  = self.get_ltp(instrument_key)
            entry_price = self.positions[instrument_key]["price"]
            pnl_pct = (exit_price - entry_price) / entry_price * 100
            self.daily_pnl += pnl_pct
            log.info(f"[SELL] {instrument_key} @ Rs.{exit_price} | PnL: {pnl_pct:.2f}%")
            self._log("SELL", instrument_key, quantity, exit_price, pnl_pct)
            del self.positions[instrument_key]
            return True
        except ApiException as e:
            log.error(f"[ERROR] SELL failed: {e}")
            return False

    def check_sl_tp(self, instrument_key):
        if instrument_key not in self.positions:
            return
        ltp   = self.get_ltp(instrument_key)
        if not ltp: return
        entry = self.positions[instrument_key]["price"]
        qty   = self.positions[instrument_key]["qty"]
        chg   = (ltp - entry) / entry * 100

        if chg <= -CONFIG["stop_loss_pct"]:
            log.warning(f"[SL] {instrument_key} hit stop loss! ({chg:.2f}%)")
            self.sell(instrument_key, qty)
        elif chg >= CONFIG["take_profit_pct"]:
            log.info(f"[TP] {instrument_key} hit take profit! ({chg:.2f}%)")
            self.sell(instrument_key, qty)

    def close_all(self):
        log.info("[EOD] Closing all positions...")
        for key, pos in list(self.positions.items()):
            self.sell(key, pos["qty"])

    def _log(self, side, key, qty, price, pnl=None):
        self.trade_log.append({
            "time": datetime.now().isoformat(),
            "side": side, "symbol": key,
            "qty": qty, "price": price, "pnl": pnl
        })
        pd.DataFrame(self.trade_log).to_csv("trades.csv", index=False)


# ── Main Bot Loop ─────────────────────────────────────────
def run_bot():
    log.info("=" * 55)
    log.info("  AI Trading Bot - Indian Stock Market (Upstox)")
    log.info("=" * 55)

    # Authenticate
    token      = get_access_token()
    api_client = get_upstox_client(token)
    trader     = TradeManager(api_client)
    model_path = "model.pkl"
    retrain_counter = 0

    symbols = CONFIG["symbols"]
    log.info(f"[BOT] Trading: {', '.join([s['name'] for s in symbols])}")

    # Train initial model
    first_sym = symbols[0]
    df = fetch_ohlcv(api_client, first_sym["key"], CONFIG["interval"])
    if df is not None:
        df = add_features(df)
        if os.path.exists(model_path):
            model, scaler = load_model(model_path)
        else:
            model, scaler = train_model(df.copy(), model_path)

    while True:
        try:
            now = datetime.now()

            # Check market hours
            if not is_market_open():
                log.info(f"[WAIT] Market closed. Time: {now.strftime('%H:%M')}. Sleeping 5 min...")
                time.sleep(300)
                continue

            # Close all positions at 3:15 PM
            if now.hour == 15 and now.minute >= 15:
                trader.close_all()
                log.info("[EOD] Market closing soon. All positions closed.")
                time.sleep(900)
                continue

            # Reset daily counters at 9:15 AM
            if now.hour == 9 and now.minute == 15:
                trader.daily_trades = 0
                trader.daily_pnl    = 0.0
                log.info("[RESET] Daily counters reset!")

            # Check daily loss limit
            if trader.daily_pnl <= -CONFIG["max_daily_loss_pct"]:
                log.warning("[LIMIT] Daily loss limit hit! Pausing...")
                time.sleep(3600)
                continue

            # Get Fear & Greed (same for all)
            fg_sig, fg_score = get_fear_greed()
            log.info(f"[F&G] Signal: {fg_sig} (Score: {fg_score})")

            # Analyze each symbol
            for sym in symbols:
                log.info(f"\n--- Analyzing {sym['name']} ---")

                df = fetch_ohlcv(api_client, sym["key"], CONFIG["interval"])
                if df is None or len(df) < 50:
                    continue

                df = add_features(df)
                ltp = trader.get_ltp(sym["key"])
                if not ltp:
                    continue

                log.info(f"[PRICE] {sym['name']}: Rs.{ltp:.2f}")

                # Check SL/TP
                trader.check_sl_tp(sym["key"])

                # Get signals
                t_sig, t_conf = tech_signal(df, model, scaler, CONFIG["confidence_threshold"])
                n_sig, n_score = get_india_news(sym["name"])

                # Combined signal
                final_sig, final_str = combined_signal(t_sig, t_conf, fg_sig, n_sig)
                log.info(f"[FINAL] {sym['name']}: {final_sig} (strength: {final_str:.3f})")

                # Execute
                if final_sig == "BUY":
                    trader.buy(sym["key"], sym["qty"])
                elif final_sig == "SELL":
                    trader.sell(sym["key"], sym["qty"])

            # Retrain periodically
            retrain_counter += 1
            if retrain_counter >= CONFIG["retrain_every_n_cycles"]:
                log.info("[AI] Retraining model...")
                df = fetch_ohlcv(api_client, symbols[0]["key"], CONFIG["interval"])
                if df is not None:
                    df = add_features(df)
                    model, scaler = train_model(df.copy(), model_path)
                retrain_counter = 0

            log.info(f"\n[WAIT] Sleeping {CONFIG['sleep_seconds']}s...\n")
            time.sleep(CONFIG["sleep_seconds"])

        except KeyboardInterrupt:
            log.info("[STOP] Bot stopped.")
            trader.close_all()
            break
        except Exception as e:
            log.error(f"[ERROR] {e}", exc_info=True)
            time.sleep(60)


if __name__ == "__main__":
    run_bot()
