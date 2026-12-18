"""Time our agent per game at several Gumbel simulation counts (vs the 600 s per-game pool)."""
import sys, time, json
sys.path.insert(0, '.')
from ptcg.match import AgentSpec, play_match
D = 'data/derived/field_1206'
deck = f'{D}/1652a67e.csv'
opps = ['1652a67e', '5b3c6b0f', 'f23b6ed6', 'a83311a9']
for name, kw in [('none', {}), ('g16', {'mode':'gumbel','sims':16}), ('g32', {'mode':'gumbel','sims':32}),
                 ('g64', {'mode':'gumbel','sims':64}), ('g128', {'mode':'gumbel','sims':128})]:
    kw = dict(kw, guess='none', value='blind', threads=1)
    if name == 'none': kw = {'mode':'none','guess':'none','threads':1}
    tot = 0; games = 0; srch = 0; sims = 0
    for i, o in enumerate(opps):
        me = AgentSpec('ps', deck, kw).build(i); op = AgentSpec('ps', f'{D}/{o}.csv', {'mode':'none','guess':'none','threads':1}).build(100+i)
        # time only our agent's calls
        t = [0.0]
        def wrap(obs, _a=me):
            s = time.perf_counter(); r = _a(obs); t[0] += time.perf_counter() - s; return r
        res = play_match([wrap, op], bo=3, game_seed=7000+i)
        n = len(getattr(res, 'games', []) or []) or 2
        tot += t[0]; games += n
        st = getattr(me, 'stats', None) or getattr(getattr(me, 'agent', None), 'stats', {}) or {}
        srch += st.get('searched', 0); sims += st.get('sims', 0)
    print(json.dumps({'cfg': name, 'sec_per_game': round(tot/games, 1), 'searched_per_game': round(srch/games, 1),
                      'sec_per_search': round(tot/max(srch,1), 2), 'sims_per_search': round(sims/max(srch,1), 1)}), flush=True)
