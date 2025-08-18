import numpy as np
import math
import subprocess
import sys

n_sims = int(sys.argv[1])

for s in range(n_sims):
    sim_dir = 'sim_'+'{0:06d}'.format(s)
    vec2 = np.load(sim_dir+'/vecs_000500.npy')
    if math.isnan(vec2[:,3].max()):
        print('remove...',s)
        subprocess.run(['rm', '-rf', sim_dir])
        print('done...')
    #
#
