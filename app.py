import uvicorn, webbrowser, threading
if __name__ == '__main__':
    threading.Timer(1.5,lambda:webbrowser.open('http://127.0.0.1:7860')).start()
    uvicorn.run('studio.server:app',host='127.0.0.1',port=7860,log_level='info')
