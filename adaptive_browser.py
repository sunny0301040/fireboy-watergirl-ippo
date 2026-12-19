from adaptive_train import *
from workflow_utils import URL,open_forest_level,wait_level_ready
from playwright.sync_api import sync_playwright
from firewater_env import FirewaterEnv
class LongSession:
    def __init__(self):
        self.pw=sync_playwright().start()
        self.b=self.pw.chromium.launch(channel='chrome',headless=True)
        self.open()
    def open(self):
        page=self.b.new_page(viewport={'width':1280,'height':720})
        page.goto(URL,wait_until='domcontentloaded',timeout=180000)
        page.wait_for_function("()=>window.Phaser?.GAMES?.find(Boolean)?.state?.current==='menu'",timeout=720000)
        open_forest_level(page)
        wait_level_ready(page,timeout=180000)
        self.env=FirewaterEnv(page,max_steps=1200,action_repeat=8)
        setup(self.env)
    def close(self):
        self.env.close()
        self.env.page.close()
@contextmanager
def long_session():
    s=LongSession()
    try:yield s
    finally:s.b.close();s.pw.stop()
if __name__=='__main__':
    q=restore('u10')
    with frozen(q),long_session() as s:
        for m in ['pool','fartherF','flightF']:evaluate(s,q,OUT/'validation/u10',m)

