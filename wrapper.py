import subprocess
import time

p1 = subprocess.Popen(['python', 'live_data_fetching.py'])
time.sleep(10)
p2 = subprocess.Popen(['python', 'real_trading_bot.py'])

p1.wait()
p2.wait()
