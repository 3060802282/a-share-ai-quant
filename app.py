from flask import Flask, render_template, jsonify
from pathlib import Path
from datetime import datetime
import threading, subprocess, sys, csv
app=Flask(__name__); BASE=Path(__file__).resolve().parent
REPORT=BASE/"reports"/"latest_report.md"; OUT=BASE/"reports"
state={"running":False,"last_run":None,"error":None}; lock=threading.Lock()
def rows():
    fs=sorted(OUT.glob("candidates_*.csv"),key=lambda p:p.stat().st_mtime,reverse=True)
    if not fs:return []
    try:
        with fs[0].open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))[:30]
    except:return []
@app.get("/")
def home():
    return render_template("index.html",rows=rows(),report=REPORT.read_text(encoding="utf-8") if REPORT.exists() else "")
@app.get("/api/status")
def status():return jsonify(state)
@app.post("/api/scan")
def scan():
    if state["running"]:return jsonify(ok=False,message="扫描正在运行"),409
    def task():
        with lock:
            state.update(running=True,error=None)
            try:
                p=subprocess.run([sys.executable,str(BASE/"scanner.py")],cwd=BASE,capture_output=True,text=True,timeout=2400)
                state["last_run"]=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if p.returncode:state["error"]=(p.stderr or p.stdout)[-1500:]
            except Exception as e:state["error"]=str(e)
            finally:state["running"]=False
    threading.Thread(target=task,daemon=True).start()
    return jsonify(ok=True,message="扫描已启动，稍后刷新页面查看结果")
if __name__=="__main__":
    import os
    app.run(host="0.0.0.0",port=int(os.getenv("PORT",10000)))
