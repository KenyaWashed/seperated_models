# Venues (checked 2026-12-11)

Realistic odds given the current evidence (small-scale from-scratch study + a 0.6B merge that leads HRM-Text-1B on
5/6 tasks, not yet 6/6; an external mock review scored the draft about 2.5/5).

| Venue | Deadline | Fit | Odds |
|---|---|---|---|
| ICLR 2027 workshops (modularity / merging / efficient LMs, if accepted) | suggested 1 Feb 2027; notification 26 Feb | exact merge, topology, degree rule, negative results | high |
| TMLR (rolling) | any time | careful empirical study with negative results; no novelty bar | high |
| ACL 2027 via ARR (Findings) | ~16 Feb 2027 (estimate, unconfirmed) | HRM-line task-expert merging, forgetting analysis | medium if 6/6 holds under one protocol |
| COLM 2027 | not announced (2026 was 31 Mar) | language-model composition | medium |
| ICML 2027 main | abstract 14 Jan, paper 22 Jan 2027 (official) | needs a scale-up beyond d=64 experts | low |

Plan: TMLR or an ICLR 2027 workshop first (needs: 6/6 or a clean 5/6 story, full random-sample evals, seeds);
upgrade to ARR/COLM if the merge beats HRM on all six tasks and holds against <10B models.
Sources: icml.cc/Conferences/2027/Dates, iclr.cc/Conferences/2027/WorkshopGuidelines, mldeadlines.com/conference/colm.
