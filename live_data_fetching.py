import time
import requests
import pandas as pd
import json
import ta  # Install with `pip install ta`

# CSV file path for storing data
csv_path = "live_data.csv"

# Columns from Binance API response
binance_columns = [
    "open_time", "open", "high", "low", "close", "volume", "close_time", 
    "quote_asset_volume", "number_of_trades", "taker_buy_base_asset_volume", 
    "taker_buy_quote_asset_volume", "ignore"
]

# Model input columns (must match exactly)
INPUT_COLUMNS = [
    'Open', 'High', 'Low', 'Close', 'Volume',
    'RSI_14', 'EMA_20', 'SMA_50',
    'MACD', 'MACD_signal',
    'BB_upper', 'BB_middle', 'BB_lower'
]

while True:
    # Fetch latest 50 candles from Binance
    params = {
        "symbol": "BTCUSDT",
        "interval": "5m",
        "limit": "100"
    }
    response = requests.get("https://api.binance.com/api/v3/klines", params=params)
    data = json.loads(response.content.decode('utf-8'))
    df_new = pd.DataFrame(data, columns=binance_columns)

    # Convert data types and timestamps
    df_new["open_time"] = pd.to_datetime(df_new["open_time"], unit='ms')
    df_new["close_time"] = pd.to_datetime(df_new["close_time"], unit='ms')
    for col in ["open", "high", "low", "close", "volume"]:
        df_new[col] = df_new[col].astype(float)

    # Rename Binance OHLCV columns to match model input column names
    df_new.rename(columns={
        'open': 'Open',
        'high': 'High',
        'low': 'Low',
        'close': 'Close',
        'volume': 'Volume'
    }, inplace=True)

    # Calculate technical indicators on OHLCV
    ohlcv_df = df_new[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    ohlcv_df['RSI_14'] = ta.momentum.RSIIndicator(ohlcv_df['Close'], window=14).rsi()
    ohlcv_df['EMA_20'] = ta.trend.EMAIndicator(ohlcv_df['Close'], window=20).ema_indicator()
    ohlcv_df['SMA_50'] = ta.trend.SMAIndicator(ohlcv_df['Close'], window=50).sma_indicator()
    macd = ta.trend.MACD(ohlcv_df['Close'])
    ohlcv_df['MACD'] = macd.macd()
    ohlcv_df['MACD_signal'] = macd.macd_signal()
    bb = ta.volatility.BollingerBands(ohlcv_df['Close'], window=20, window_dev=2)
    ohlcv_df['BB_upper'] = bb.bollinger_hband()
    ohlcv_df['BB_middle'] = bb.bollinger_mavg()
    ohlcv_df['BB_lower'] = bb.bollinger_lband()

    # Add open_time for merging and saving
    ohlcv_df['open_time'] = df_new['open_time']

    # Reorder columns to: open_time + INPUT_COLUMNS
    final_df = ohlcv_df[['open_time'] + INPUT_COLUMNS]

    # Load existing dataset or create empty
    try:
        df_existing = pd.read_csv(csv_path, parse_dates=['open_time'])
    except FileNotFoundError:
        df_existing = pd.DataFrame(columns=['open_time'] + INPUT_COLUMNS)

    # Combine, remove duplicates, keep only last 300 candles
    df_combined = pd.concat([df_existing, final_df])
    df_combined.drop_duplicates(subset=['open_time'], keep='last', inplace=True)
    df_combined.sort_values('open_time', inplace=True)
    df_combined = df_combined.iloc[-300:]

    # Save updated data to CSV
    df_combined.to_csv(csv_path, index=False)

    print(f"Updated dataset saved. Last candle: {df_combined['open_time'].max()}")

    # Sleep for 5 minutes (300 seconds) before next update
    time.sleep(300)
