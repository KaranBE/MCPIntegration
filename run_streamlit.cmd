@echo off
cd /d C:\Users\karan\Downloads\MCPIntegration
set PYTHONUTF8=1
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501 --server.address localhost --server.fileWatcherType none >> "%TEMP%\mcpintegration-streamlit.log" 2>&1
