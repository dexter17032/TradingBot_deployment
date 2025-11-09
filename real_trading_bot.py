import time
import pickle
import pandas as pd
import numpy as np
import threading

# -------------------- Configuration --------------------
CSV_PATH = "live_data.csv"  # Your existing CSV file being updated by the other program
MODEL_PATH = "best_chromosome.pkl"

# Trading parameters
CAPITAL = 10000.0
RISK_PER_TRADE = 0.05
FEE_RATE = 0.001
SLIPPAGE_PCT = 0.002
SL_PCT = 0.03  # 3% stop loss
TP_PCT = 0.06  # 6% take profit
manual_command = None

# Model input columns
INPUT_COLUMNS = [
    'Open', 'High', 'Low', 'Close', 'Volume',
    'RSI_14', 'EMA_20', 'SMA_50',
    'MACD', 'MACD_signal',
    'BB_upper', 'BB_middle', 'BB_lower'
]

# Neural network architecture
H1_SIZE = 32
H2_SIZE = 16
OUTPUT_SIZE = 3

# -------------------- Load Model --------------------
print("Loading trained model...")
with open(MODEL_PATH, "rb") as f:
    model_data = pickle.load(f)
    best_chromosome = model_data["chromosome"]
    WINDOW_SIZE = model_data["window_size"]
    print(f"Model loaded. Window size: {WINDOW_SIZE}")

# -------------------- Helper Functions --------------------
def relu(x):
    return np.maximum(0, x)

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def decode_chromosome(chromosome, window_size):
    input_size = len(INPUT_COLUMNS) * window_size
    idx = 0
    w1_size = input_size * H1_SIZE
    b1_size = H1_SIZE
    w2_size = H1_SIZE * H2_SIZE
    b2_size = H2_SIZE
    w3_size = H2_SIZE * OUTPUT_SIZE
    b3_size = OUTPUT_SIZE
    
    w1 = np.reshape(chromosome[idx:idx + w1_size], (input_size, H1_SIZE)); idx += w1_size
    b1 = np.reshape(chromosome[idx:idx + b1_size], (b1_size,)); idx += b1_size
    w2 = np.reshape(chromosome[idx:idx + w2_size], (H1_SIZE, H2_SIZE)); idx += w2_size
    b2 = np.reshape(chromosome[idx:idx + b2_size], (b2_size,)); idx += b2_size
    w3 = np.reshape(chromosome[idx:idx + w3_size], (H2_SIZE, OUTPUT_SIZE)); idx += w3_size
    b3 = np.reshape(chromosome[idx:idx + b3_size], (b3_size,))
    
    return w1, b1, w2, b2, w3, b3

def forward_pass(features_flat, chromosome, window_size):
    w1, b1, w2, b2, w3, b3 = decode_chromosome(chromosome, window_size)
    h1 = relu(np.dot(features_flat, w1) + b1)
    h2 = relu(np.dot(h1, w2) + b2)
    out = softmax(np.dot(h2, w3) + b3)
    return out

def prepare_features_for_prediction(data, window_size):
    """Prepare the last window_size rows for prediction"""
    if len(data) < window_size:
        return None
    
    # Get last window_size rows
    recent_data = data.tail(window_size)[INPUT_COLUMNS].values.astype(float)
    
    # Normalize using statistics from the data
    means = np.nanmean(recent_data, axis=0)
    stds = np.nanstd(recent_data, axis=0) + 1e-8
    normalized = (recent_data - means) / stds
    
    return normalized.flatten()

def execute_trade(action, current_price, balance, position):
    """
    Execute trade logic on each price tick.
    action: 0=BUY/LONG, 1=HOLD, 2=SELL/SHORT
    Returns: updated balance, updated position, trade_info, should_open_next_tick
    """
    trade_info = None
    should_open_next_tick = False

    # --- 1. Handle an open position ---
    if position is not None:
        if action == 1:
            # HOLD: Do nothing, stay in position
            return balance, position, None, False
        # Action flip: closing current position if needed
        if (position['type'] == 'long' and action == 2) or \
           (position['type'] == 'short' and action == 0):
            # Close position
            if position['type'] == 'long':
                exit_price = current_price * (1 - SLIPPAGE_PCT)
                pnl = position['size'] * (exit_price - position['entry_price'])
            else:
                exit_price = current_price * (1 + SLIPPAGE_PCT)
                pnl = position['size'] * (position['entry_price'] - exit_price)
            fee = abs(exit_price * position['size']) * FEE_RATE
            balance += pnl - fee
            trade_info = {
                'action': 'close',
                'type': position['type'],
                'entry_price': position['entry_price'],
                'exit_price': exit_price,
                'pnl': pnl - fee,
                'balance': balance
            }
            position = None
            # REQUEST to open next tick (will take action again next loop)
            return balance, position, trade_info, True

        # If no flip and not holding, just return
        return balance, position, None, False

    # --- 2. If no open position: check for new trade (after a close or initially) ---
    if position is None:
        if action == 0:  # BUY/LONG
            sl_price = current_price * (1 - SL_PCT)
            risk_amount = balance * RISK_PER_TRADE
            size = risk_amount / (current_price * (1 + SLIPPAGE_PCT) - sl_price + 1e-12)
            entry_price = current_price * (1 + SLIPPAGE_PCT)
            fee = abs(entry_price * size) * FEE_RATE
            balance -= fee
            position = {
                'type': 'long',
                'entry_price': entry_price,
                'stop_loss': sl_price,
                'take_profit': current_price * (1 + TP_PCT),
                'size': size,
                'entry_time': pd.Timestamp.now()
            }
            trade_info = {
                'action': 'open',
                'type': 'long',
                'entry_price': entry_price,
                'size': size,
                'sl': sl_price,
                'tp': position['take_profit'],
                'balance': balance
            }
        elif action == 2:  # SELL/SHORT
            sl_price = current_price * (1 + SL_PCT)
            risk_amount = balance * RISK_PER_TRADE
            size = risk_amount / (sl_price - current_price * (1 - SLIPPAGE_PCT) + 1e-12)
            entry_price = current_price * (1 - SLIPPAGE_PCT)
            fee = abs(entry_price * size) * FEE_RATE
            balance -= fee
            position = {
                'type': 'short',
                'entry_price': entry_price,
                'stop_loss': sl_price,
                'take_profit': current_price * (1 - TP_PCT),
                'size': size,
                'entry_time': pd.Timestamp.now()
            }
            trade_info = {
                'action': 'open',
                'type': 'short',
                'entry_price': entry_price,
                'size': size,
                'sl': sl_price,
                'tp': position['take_profit'],
                'balance': balance
            }
    return balance, position, trade_info, False

def input_thread():
    global manual_command
    while True:
        cmd = input("MANUAL CMD (buy/sell/hold/clear): ").strip().lower()
        if cmd in ["buy", "sell", "hold"]:
            manual_command = cmd
            print(f"[Manual override set: {cmd.upper()}]")
        elif cmd == "clear":
            manual_command = None
            print("[Manual override cleared]")



# -------------------- Main Trading Loop --------------------
def live_trading_loop():
    """Main loop for live trading - reads from CSV updated by other program"""
    balance = CAPITAL
    position = None
    trade_count = 0
    last_timestamp = None
    pending_open = False
    pending_action = None
    
    print(f"\n{'='*60}")
    print(f"Starting Live Trading Bot")
    print(f"Initial Capital: ${balance:.2f}")
    print(f"Reading from: {CSV_PATH}")
    print(f"{'='*60}\n")
    
    while True:
        try:
            # Read the CSV file
            df = pd.read_csv(CSV_PATH, parse_dates=['open_time'])
            
            # Check if new candle has arrived
            current_timestamp = df['open_time'].iloc[-1]
            
            if last_timestamp == current_timestamp:
                # No new candle yet, wait before checking again
                time.sleep(5)
                continue
            
            last_timestamp = current_timestamp
            print(f"\n[{pd.Timestamp.now()}] New candle detected: {current_timestamp}")
            
            # Check if we have enough data
            if len(df) < WINDOW_SIZE:
                print(f"Not enough data yet. Have {len(df)}, need {WINDOW_SIZE}")
                time.sleep(5)
                continue
            
            # Prepare features for prediction
            features = prepare_features_for_prediction(df, WINDOW_SIZE)
            
            if features is None:
                print("Could not prepare features")
                time.sleep(5)
                continue
            
            # Get model prediction
            output = forward_pass(features, best_chromosome, WINDOW_SIZE)
            model_action = int(np.argmax(output))
            action_names = ["BUY/LONG", "HOLD", "SELL/SHORT"]
            
            # Get current price
            current_price = float(df['Close'].iloc[-1])
            
            print(f"Model Output: {output}")
            print(f"Predicted Action: {action_names[model_action]}")
            print(f"Current BTC Price: ${current_price:.2f}")
            print(f"Current Balance: ${balance:.2f}")
            
            # Apply manual override if set
            global manual_command
            if manual_command is not None:
                action = {"buy":0, "hold":1, "sell":2}[manual_command]
                print(f"Manual override action: {action_names[action]}")
            else:
                # Determine which action to use (pending open defers new opens)
                if pending_open:
                    action = pending_action
                    pending_open = False
                    print(f"Pending open action triggered: {action_names[action]}")
                else:
                    action = model_action
            
            # Execute trade with chosen action
            balance, position, trade_info, should_open_next_tick = execute_trade(
                action, current_price, balance, position)
            
            # If close happened and we should open new position next tick, setup pending open
            if should_open_next_tick:
                if action == 0:  # Just closed LONG, next open SHORT
                    pending_action = 2
                elif action == 2:  # Just closed SHORT, next open LONG
                    pending_action = 0
                pending_open = True
            
            # Log trade if executed
            if trade_info:
                trade_count += 1
                print(f"\n{'*'*60}")
                print(f"TRADE #{trade_count} EXECUTED")
                print(f"Action: {trade_info['action'].upper()} {trade_info['type'].upper()}")
                if trade_info['action'] == 'open':
                    print(f"Entry Price: ${trade_info['entry_price']:.2f}")
                    print(f"Size: {trade_info['size']:.6f} BTC")
                    print(f"Stop Loss: ${trade_info['sl']:.2f}")
                    print(f"Take Profit: ${trade_info['tp']:.2f}")
                else:
                    print(f"Entry: ${trade_info['entry_price']:.2f} -> Exit: ${trade_info['exit_price']:.2f}")
                    print(f"PnL: ${trade_info['pnl']:.2f}")
                print(f"New Balance: ${trade_info['balance']:.2f}")
                print(f"{'*'*60}\n")
            
            # Display current position
            if position:
                unrealized_pnl = 0
                if position['type'] == 'long':
                    unrealized_pnl = position['size'] * (current_price - position['entry_price'])
                else:
                    unrealized_pnl = position['size'] * (position['entry_price'] - current_price)
                
                print(f"\nCurrent Position: {position['type'].upper()}")
                print(f"Entry: ${position['entry_price']:.2f} | Size: {position['size']:.6f} BTC")
                print(f"Unrealized PnL: ${unrealized_pnl:.2f}")
                print(f"Total Equity: ${balance + unrealized_pnl:.2f}")
            else:
                print(f"\nNo open position")
            
        except Exception as e:
            print(f"\nError occurred: {str(e)}")
            import traceback
            traceback.print_exc()
            print("Retrying in 5 seconds...")
            time.sleep(5)

# -------------------- Run --------------------
if __name__ == "__main__":
    threading.Thread(target=input_thread, daemon=True).start()
    live_trading_loop()