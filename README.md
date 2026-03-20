# AI Trading Bot - Indian Stock Market (Upstox)

## Files
- `bot.py` - Main trading bot
- `config.py` - Settings
- `requirements.txt` - Dependencies
- `Procfile` - Railway deployment

## Setup Steps

### Step 1 - Get Upstox API Keys
1. Go to https://developer.upstox.com
2. Login → Create App
3. Note your API Key and Secret

### Step 2 - Get TOTP Key
1. Open Upstox app on phone
2. Go to Profile → Security → 2FA
3. Note the TOTP secret key

### Step 3 - Get Auth Code (Daily)
Run this URL in browser daily:
```
https://api-v2.upstox.com/login/authorization/dialog?client_id=YOUR_API_KEY&redirect_uri=http://localhost&response_type=code
```
After login, copy the `code` from the redirected URL

### Step 4 - Set Environment Variables on Railway
```
UPSTOX_API_KEY=your_api_key
UPSTOX_API_SECRET=your_api_secret
UPSTOX_TOTP_KEY=your_totp_key
```

### Step 5 - Update config.py
Add your auth_code daily in config.py

## Stocks Included
- HDFCBANK
- ICICIBANK  
- SBIN
- RELIANCE
- AXISBANK

## Features
- Technical Analysis (RSI, MACD, EMA, etc.)
- Fear & Greed Index
- Indian News Sentiment
- Auto Stop Loss & Take Profit
- Auto closes all positions at 3:15 PM
- Only trades during market hours 9:15 AM - 3:30 PM
