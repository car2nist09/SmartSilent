# Smart Silent

Classifies your contacts as HIGH / MEDIUM / LOW priority from call-log metadata
(frequency, duration, time of day, answer rate) using K-Nearest Neighbors, and suggests
when low-priority callers can be silenced.

## Run
1. `pip3 install -r requirements.txt`
2. `python3 app.py` and open http://127.0.0.1:5001
3. Click **Try with sample data**, or upload your own Android call log as CSV

Run Online-https://smartsilent.onrender.com

Uploads are processed in memory and never stored. Do not commit real call logs.

