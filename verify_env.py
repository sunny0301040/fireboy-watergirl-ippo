"""Run the browser environment acceptance checks; no policy training yet."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import traceback

from firewater_env import FirewaterEnv

URL='https://apps.ak-ioi.com/fireboy-and-watergirl/A/dist/gameIndex.html'


def fingerprint(snapshot):
    values=[]
    for role in ('fireboy','watergirl'):
        body=snapshot['actors'][role]['body'];values.extend(body['position'].values());values.extend(body['velocity'].values())
    for d in snapshot['devices']:
        values.extend(d['body']['position'].values());values.append(d['raw_state'])
    return values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes',type=int,default=5)
    parser.add_argument('--max-steps',type=int,default=40)
    parser.add_argument('--action-repeat',type=int,default=8)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--close-on-error',action='store_true',help='Close Chrome immediately after a failed check instead of waiting for Enter.')
    args=parser.parse_args()
    if args.episodes<1 or args.max_steps<2:parser.error('Use episodes>=1 and max-steps>=2.')
    out=Path('env_check_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    report={'schema_version':'firewater.env_check.v1','package_version':'1.0.1','passed':False,'checks':{},'episodes':[],
            'config':vars(args),'dt':1/60,'policy':'random; environment acceptance test'}
    env=None;browser=None;page=None;report_written=False
    report_path=out/'env_check.json'
    def phase(name,label):
        report['phase']=name
        print(label,flush=True)
    def save_report():
        nonlocal report_written
        if report_written:return
        with report_path.open('x',encoding='utf-8') as stream:
            json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
        report_written=True
        print('Report:',report_path.resolve(),flush=True)
    def remember_error(error):
        report['error']=str(error);report['traceback']=traceback.format_exc()
        if page:
            try:
                report['failure_state']=page.evaluate("""() => {
                    const g=window.Phaser?.GAMES?.find(Boolean);
                    return {driver:window.__fwEnv?.status?.()??null,game_state:g?.state?.current??null,
                        game_paused:g?.paused??null,physics_paused:g?.physics?.box2d?.paused??null,
                        has_focus:document.hasFocus(),visibility_state:document.visibilityState};
                }""")
            except Exception as diagnostic_error:report['diagnostic_error']=str(diagnostic_error)
        print('檢查未通過：',str(error),flush=True)
        print('失敗階段：',report.get('phase','startup'),flush=True)
    from playwright.sync_api import sync_playwright
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel='chrome',headless=False)
            try:
                phase('startup','[1/5] 開啟遊戲，等待進入關卡。')
                page=browser.new_page(viewport={'width':1280,'height':720})
                page.goto(URL,wait_until='domcontentloaded')
                input('請進入 forest_01，角色出現後回 Terminal 按 Enter；接下來會自動檢查，請勿手動操作角色：')
                page.bring_to_front()
                phase('startup_ready','[1/5] 等待遊戲恢復焦點、開場完成與暫停解除。')
                page.wait_for_function("() => {const g=window.Phaser?.GAMES?.find(Boolean),s=g?.state?.getCurrentState();return g?.state?.current==='level'&&s?.levelStarted&&!g.paused&&!g.state.fading&&g.physics.box2d.paused===false;}",timeout=30000)
                phase('install_driver','[1/5] 安裝固定步進控制。')
                env=FirewaterEnv(page,max_steps=args.max_steps,action_repeat=args.action_repeat)
                phase('initial_reset','[1/5] 讀取初始 Observation。')
                obs,info=env.reset(seed=args.seed)
                report['observation_size']=env.encoder.size;report['feature_names']=env.encoder.names
                report['checks']['observation_space']=env.observation_space.contains(obs)
                # Jump leaves moving bodies in the air, so a freeze check cannot
                # pass merely because both characters happened to be standing still.
                phase('freeze_check','[2/5] 跳躍後停止 step，檢查物理與時間是否固定。')
                _,_,term,trunc,info=env.step((5,5))
                if term or trunc:raise RuntimeError('Initial movement ended the episode; cannot perform the freeze check.')
                before=page.evaluate('() => window.__fwEnv.read()');status=page.evaluate('() => window.__fwEnv.status()')
                page.wait_for_timeout(700)
                after=page.evaluate('() => window.__fwEnv.read()');status_after=page.evaluate('() => window.__fwEnv.status()')
                drift=max(abs(a-b) for a,b in zip(fingerprint(before),fingerprint(after)))
                frozen=drift<=1e-8 and status_after['physics_frames']==status['physics_frames'] and after['game_time_ms']==before['game_time_ms']
                report['checks']['freeze_without_step']={'passed':frozen,'maximum_drift':drift,'wall_wait_ms':700}
                if not frozen:raise RuntimeError('Game advanced while Python was not stepping.')
                phase('reset_before_dual','[3/5] 呼叫原版 Retry，等待淡出、載入與開場流程。')
                env.reset(seed=args.seed)
                phase('dual_action_check','[3/5] 檢查火人右移、水人左移。')
                start=page.evaluate('() => window.__fwEnv.read()')
                _,_,term,trunc,info=env.step((2,1))
                dx={role:info['snapshot']['actors'][role]['body']['position']['x']-start['actors'][role]['body']['position']['x'] for role in ('fireboy','watergirl')}
                dual=dx['fireboy']>.1 and dx['watergirl']<-.1
                report['checks']['independent_joint_action']={'passed':dual,'dx':dx,'physics_frames':info['physics_frames']}
                if not dual:raise RuntimeError('Independent right/left controls did not move both characters as expected.')
                step_seconds=0.;total_steps=0
                with (out/'transitions.jsonl').open('x',encoding='utf-8') as log:
                    for episode in range(args.episodes):
                        phase(f'reset_episode_{episode+1}',f'[4/5] Reset：回合 {episode+1}/{args.episodes}。')
                        obs,info=env.reset(seed=args.seed+episode)
                        phase(f'random_episode_{episode+1}',f'[4/5] 自動操作：回合 {episode+1}/{args.episodes}。')
                        total_reward=0.;terminal=False;truncated=False
                        for index in range(args.max_steps):
                            action=env.action_space.sample();start_time=time.perf_counter()
                            obs,reward,terminal,truncated,info=env.step(action)
                            step_seconds+=time.perf_counter()-start_time;total_steps+=1;total_reward+=reward
                            if not env.observation_space.contains(obs):raise RuntimeError('Invalid observation.')
                            if not terminal and info['physics_frames']!=args.action_repeat:raise RuntimeError('Incorrect action repeat.')
                            if abs(info['physics_seconds']-info['physics_frames']/60)>1e-8:raise RuntimeError('Physics dt is not constant.')
                            entry={'episode':episode,'step':index+1,'actions':[int(a) for a in action],
                                'reward':reward,'terminated':terminal,'truncated':truncated,
                                'physics_frames':info['physics_frames'],'physics_seconds':info['physics_seconds'],
                                'gems_collected':info['gems_collected'],'success':info['success'],'reward_parts':info['reward_parts']}
                            log.write(json.dumps(entry,ensure_ascii=False,allow_nan=False)+'\n');log.flush()
                            if terminal or truncated:break
                        report['episodes'].append({'episode':episode,'steps':index+1,'reward':total_reward,
                            'terminated':terminal,'truncated':truncated,'success':info['success'],
                            'gems_collected':info['gems_collected'],'physics_seconds':info['episode_physics_seconds']})
                        print(f'Episode {episode+1}/{args.episodes}: steps={index+1}, terminated={terminal}, truncated={truncated}, reward={total_reward:.3f}')
                report['checks']['fixed_physics_steps']=True
                report['checks']['automatic_retries']=len(report['episodes'])==args.episodes
                report['joint_steps_per_second_excluding_reset']=total_steps/max(step_seconds,1e-9)
                report['passed']=True
                phase('complete','[5/5] 全部檢查完成。')
                print('PASS：Observation、停止更新、雙角色動作、固定物理步長及連續 Reset。')
            except Exception as error:
                remember_error(error)
                save_report()
                if not args.close_on_error:
                    print('Chrome 已保留供查看。報告已存好，可先提供 env_check.json。',flush=True)
                    try:input('回 Terminal 按 Enter 才會關閉 Chrome：')
                    except (EOFError,KeyboardInterrupt):pass
            finally:
                if env:env.close()
                if browser:
                    try:browser.close()
                    except Exception:pass
    except KeyboardInterrupt:
        report['error']='user_stopped';print('已停止，保留目前檢查結果。')
    except Exception as error:
        remember_error(error)
    finally:
        # One new file, once at the end: no repeated Windows replace operation.
        save_report()
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
