"""
============================================================
  Upstox Bot Configuration
  Indian Stock Market - AI Trading Bot
============================================================
"""

CONFIG = {
    # ── API Keys (leave empty - use Railway environment variables)
    "api_key":      "",   # UPSTOX_API_KEY
    "api_secret":   "",   # UPSTOX_API_SECRET
    "totp_key":     "",   # UPSTOX_TOTP_KEY (from Upstox app)
    "auth_code":    "",   # Get fresh every day from Upstox
    "redirect_uri": "http://localhost",

    # ── Stocks to Trade ───────────────────────────────────
    # instrument_key format: NSE_EQ|ISIN or NSE_INDEX|Nifty Bank
    "symbols": [
        {"name": "HDFCBANK",  "key": "NSE_EQ|INE040A01034", "qty": 1},
        {"name": "ICICIBANK", "key": "NSE_EQ|INE090A01021", "qty": 1},
        {"name": "SBIN",      "key": "NSE_EQ|INE062A01020", "qty": 1},
        {"name": "RELIANCE",  "key": "NSE_EQ|INE002A01018", "qty": 1},
        {"name": "AXISBANK",  "key": "NSE_EQ|INE238A01034", "qty": 1},
    ],

    # ── Candle Interval ───────────────────────────────────
    # Options: 1minute, 5minute, 15minute, 30minute, 1day
    "interval": "30minute",

    # ── Risk Management ───────────────────────────────────
    "stop_loss_pct":      1.5,   # Stop loss at -1.5%
    "take_profit_pct":    3.0,   # Take profit at +3%
    "max_daily_loss_pct": 5.0,   # Stop if down 5% today
    "max_trades_per_day": 10,    # Max trades per day

    # ── AI Settings ───────────────────────────────────────
    "confidence_threshold": 0.58,  # Min AI confidence

    # ── Timing ────────────────────────────────────────────
    "sleep_seconds":          300,  # Check every 5 minutes
    "retrain_every_n_cycles": 20,   # Retrain every 20 cycles
}

"""
Signal Weights:
  Technical Analysis : 50%
  Fear & Greed Index : 30%  
  News Sentiment     : 20%

Market Hours: 9:15 AM - 3:30 PM IST (Mon-Fri only)
Auto closes all positions at 3:15 PM
"""
