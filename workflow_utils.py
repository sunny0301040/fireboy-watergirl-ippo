from __future__ import annotations
from contextlib import contextmanager
import csv
from datetime import datetime
import hashlib
import json,re
from pathlib import Path
import signal

from features import REWARD_V1, ROLES

URL='https://apps.ak-ioi.com/fireboy-and-watergirl/A/dist/gameIndex.html'
HERE=Path(__file__).resolve().parent
POOL_CROSSING_OUTCOMES={
    'fireboy_water_crossing':'fireboy_water_crossed',
    'watergirl_lava_crossing':'watergirl_lava_crossed',
    'both_pools_crossing':'both_pools_crossed',
}
EPISODE_PROGRESS_FIELDS=tuple(f'{role}_{metric}' for role in ROLES
    for metric in ('progress_px','first_milestone'))+tuple(POOL_CROSSING_OUTCOMES.values())


def new_directory(prefix):
    path=Path(prefix+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));path.mkdir();return path


def save_json_new(path,data):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def environment_fingerprint():
    names=('controlled_driver.js','features.py','firewater_env.py','firewater_state_reader.js','parsed_level/level_map.json')
    return {name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def pool_crossing_flags(info):
    return {flag:bool(info.get(flag,False)) for flag in POOL_CROSSING_OUTCOMES.values()}


def episode_progress(info):
    progress=info['progress_px']
    milestones=info['milestone_roles']
    row={flag:int(crossed) for flag,crossed in pool_crossing_flags(info).items()}
    for role in ROLES:
        row[f'{role}_progress_px']=progress[role]
        row[f'{role}_first_milestone']=int(role in milestones)
    return row


def reset_episode(env, *, seed=None, start_near_water=False, start_on_stairs=False, start_actions=None):
    kwargs={}
    if seed is not None:
        kwargs['seed']=seed
    if start_near_water:
        kwargs['options']={'start_near_water':True}
    elif start_on_stairs:
        kwargs['options']={'start_on_stairs':True}
    elif start_actions:
        kwargs['options']={'start_actions':start_actions}
    observation,info=env.reset(**kwargs)
    expected_mode='near_water' if start_near_water else 'stairs' if start_on_stairs else 'explored' if start_actions else 'normal'
    return observation,info.get('start_mode',expected_mode)


def load_explored_starts(path):
    """Return the (fireboy, watergirl) action strings of the starts a go_explore.py archive selected."""
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version')!='firewater.go_explore.v1' or not data.get('starts'):
        raise ValueError(f'{path} is not a Go-Explore archive with selected starts.')
    return [(start['fireboy'],start['watergirl']) for start in data['starts']]


class CsvLog:
    def __init__(self,path,fields):
        self.stream=Path(path).open('x',encoding='utf-8-sig',newline='')
        self.writer=csv.DictWriter(self.stream,fieldnames=fields);self.writer.writeheader();self.stream.flush()
    def write(self,row):self.writer.writerow(row);self.stream.flush()
    def close(self):self.stream.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


class StopRequest:
    def __init__(self):self.requested=False
    def __enter__(self):
        self.previous=signal.getsignal(signal.SIGINT)
        def handler(signum,frame):
            if self.requested:raise KeyboardInterrupt
            self.requested=True
            print('\n將在目前 transition 與模型更新完成後儲存。再次按 Ctrl+C 會立即中止。',flush=True)
        signal.signal(signal.SIGINT,handler);return self
    def __exit__(self,*args):signal.signal(signal.SIGINT,self.previous)


def diagnostic(page):
    try:
        return page.evaluate("""() => {const g=window.Phaser?.GAMES?.find(Boolean);return {
            driver:window.__fwEnv?.status?.()??null,game_state:g?.state?.current??null,
            paused:g?.paused??null,physics_paused:g?.physics?.box2d?.paused??null};}""")
    except Exception as error:return {'diagnostic_error':str(error)}


FOREST_01_FILE='tutorials/levels/forest_01.json'


def open_forest_level(page,filename=FOREST_01_FILE):
    page.wait_for_function("""() => {
        const game = window.Phaser?.GAMES?.find(Boolean);
        return game?.state?.current === 'menu' && !game.state.fading &&
            typeof game.state.getCurrentState().startTemple === 'function';
    }""", timeout=60000)
    page.evaluate("""(filename) => {
        const game = Phaser.GAMES.find(Boolean);
        const temple = game.progress.get('temples').find(item =>
            item.levels.some(level => level.filename === filename));
        if (!temple) throw new Error(filename+' is missing from the original level menu.');
        game.state.getCurrentState().startTemple(temple);
    }""",filename)
    page.wait_for_function("""() => {
        const game = Phaser.GAMES.find(Boolean);
        return game.state.current === 'levelMenu' && !game.state.fading &&
            !!game.state.getCurrentState().buttons;
    }""", timeout=60000)
    page.evaluate("""(filename) => {
        const menu = Phaser.GAMES.find(Boolean).state.getCurrentState();
        const level = menu.templeData.levels.find(item => item.filename === filename);
        menu.startLevel({data: level});
    }""",filename)


VARIANT_PREFIX='variants/'
SET_NAMES=('train','validation','test','heldout')  # list names in level_sets.json; heldout = validation + test


def expand_levels(names):
    """Level files for names of level_sets.json lists, variant sets (variants/NAME: the kept variants of
    level_variants/NAME/index.json) and single level or variant files."""
    sets=json.loads((HERE/'level_sets.json').read_text(encoding='utf-8'));files=[]
    for name in (n.strip() for n in names):
        if name in SET_NAMES:files+=sets[name]
        elif name.startswith(VARIANT_PREFIX) and not name.endswith('.json'):
            files+=list(json.loads((HERE/'level_variants'/name[len(VARIANT_PREFIX):]/'index.json').read_text(encoding='utf-8'))['kept'])
        else:files.append(name)
    return files


def variant_document(level_file):
    return json.loads((HERE/'level_variants'/level_file[len(VARIANT_PREFIX):]).read_text(encoding='utf-8'))


# Installed once per page, runs before the game's scripts: when sessionStorage holds a variant, requests for its base
# level file (XMLHttpRequest or fetch) get the variant's map from a blob URL instead. page.route would do the same but
# turns off the browser cache, so every reload downloaded all game assets again (about 12 s per level switch, not 3 s).
VARIANT_INIT_JS="""(() => {
  let v=null;try{v=JSON.parse(sessionStorage.getItem('__fwVariant')||'null');}catch(e){}
  if(!v)return;
  const blob=URL.createObjectURL(new Blob([JSON.stringify(v.tiled)],{type:'application/json'}));
  const hit=u=>{try{return new URL(String(u),location.href).pathname.endsWith('/data/'+v.base);}catch(e){return false;}};
  const open=XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open=function(m,u,...rest){return open.call(this,m,hit(u)?blob:u,...rest);};
  if(window.fetch){const f=window.fetch.bind(window);window.fetch=(u,...rest)=>f(hit(typeof u==='string'?u:u&&u.url)?blob:u,...rest);}
})()"""


def serve_variant(page,base,tiled):
    """Make the next load of the game give the variant's Tiled map for the base level's file (None: the original file)."""
    if not getattr(page,'_fw_variant_init',False):page.add_init_script(VARIANT_INIT_JS);page._fw_variant_init=True
    origin=URL.split('/fireboy-and-watergirl/')[0]
    if not page.url.startswith(origin):
        if tiled is None:return
        page.goto(URL,wait_until='domcontentloaded')
    if tiled is None:page.evaluate("() => sessionStorage.removeItem('__fwVariant')")
    else:page.evaluate("v => sessionStorage.setItem('__fwVariant',JSON.stringify(v))",{'base':base,'tiled':tiled})


def capture_level(page,filename,variant=None):
    """Capture the running level's map (level_capture.js) into parsed_level/levels/ (variants: parsed_level/variants/)
    and return its path."""
    level=page.evaluate((HERE/'level_capture.js').read_text(encoding='utf-8'))
    if level['level_path']!='data/'+filename:raise RuntimeError(f"Captured {level['level_path']}, expected {filename}.")
    if variant:
        level['variant']=variant;path=HERE/'parsed_level'/'variants'/variant[len(VARIANT_PREFIX):]
    else:path=HERE/'parsed_level'/'levels'/(Path(filename).stem+'.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(level,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    return path


def wait_level_ready(page,timeout=60000):
    page.wait_for_function("() => {const g=window.Phaser?.GAMES?.find(Boolean),s=g?.state?.getCurrentState();return g?.state?.current==='level'&&s?.levelStarted&&!g.paused&&!g.state.fading&&g.physics.box2d.paused===false;}",timeout=timeout)


def open_level_page(page,level_file=None):
    """Load the game fresh, start level_file (default forest_01; or a variant, variants/NAME/FILE.json, played on its
    base level's menu entry) and return the captured map path (None for forest_01)."""
    base=level_file;document=None
    if level_file and level_file.startswith(VARIANT_PREFIX):document=variant_document(level_file);base=document['base']
    serve_variant(page,base,document and document['tiled'])
    page.goto(URL,wait_until='domcontentloaded')
    open_forest_level(page,base or FOREST_01_FILE)
    wait_level_ready(page)
    return capture_level(page,base,variant=level_file if document else None) if level_file else None


def switch_level(env,level_file):
    """Reload the game on another level and rebuild the environment's map, encoder and reward for it."""
    if getattr(env,'level_file',None)==level_file:return False
    env.close()
    path=open_level_page(env.page,level_file)
    env.load_level(env.page,path or HERE/'parsed_level'/'level_map.json')
    env.level_file=level_file
    return True


@contextmanager
def game_environment(*,max_steps,action_repeat,on_error,close_on_error=False,headless=False,reward_condition=REWARD_V1,level_file=None,observation='forest01'):
    """level_file (a game filename such as forest/levels/forest_02.json) opens that level and builds its
    map at runtime (in a visible window when headless is False, as record_demo.py does); the default is
    forest_01 with the captured parsed_level/level_map.json, entered by hand when the window is visible."""
    from playwright.sync_api import sync_playwright
    from firewater_env import FirewaterEnv
    with sync_playwright() as pw:
        browser=None;env=None;page=None
        try:
            browser=pw.chromium.launch(channel='chrome',headless=headless)
            page=browser.new_page(viewport={'width':1280,'height':720})
            if headless or level_file:
                level_path=open_level_page(page,level_file)
            else:
                page.goto(URL,wait_until='domcontentloaded')
                input('請進入 forest_01，角色出現後回 Terminal 按 Enter；接著由程式接手操作：')
                page.bring_to_front()
                wait_level_ready(page,30000);level_path=None
            extra={'level_path':level_path} if level_path else {}
            env=FirewaterEnv(page,max_steps=max_steps,action_repeat=action_repeat,reward_condition=reward_condition,observation=observation,**extra)
            env.level_file=level_file or FOREST_01_FILE
            yield env
        except Exception as error:
            on_error(error,diagnostic(page) if page else None)
            if browser and not close_on_error and not headless:
                print('錯誤報告已儲存，Chrome 暫時保留。',flush=True)
                try:input('回 Terminal 按 Enter 才關閉 Chrome：')
                except (EOFError,KeyboardInterrupt):pass
            raise
        finally:
            if env:env.close()
            if browser:
                try:browser.close()
                except Exception:pass
