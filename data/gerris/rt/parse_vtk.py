import sys
import os
import glob
import numpy as np
import json

sim_dir = sys.argv[1]
if sim_dir[-1] != '/':
    sim_dir += '/'
vtk_filenames = glob.glob(sim_dir+'*.vtk')
vtk_filenames = sorted(vtk_filenames)

fields_metadata = []
tdx = 0
for vtk_filename in vtk_filenames:
    base_filename = os.path.basename(vtk_filename)
    vtk_file = open(vtk_filename, 'r')

    parsing_points = False
    parsing_U = False
    parsing_V = False

    n_parsed_points = 0
    n_parsed_u = 0
    n_parsed_v = 0

    for line in vtk_file:
        line = line.rstrip()
        if 'LOOKUP_TABLE' in line:
            continue

        if 'POINTS' in line:
            N = int(line.split(' ')[1])
            all_data = np.zeros((N, 4), dtype = np.float32)
            parsing_points = True
            parsing_U = False
            parsing_V = False
            pdx = 0
            continue
        #
        elif 'SCALARS U' in line:
            parsing_points = False
            parsing_U = True
            parsing_V = False
            pdx = 0
            continue
        #
        elif 'SCALARS V' in line:
            parsing_points = False
            parsing_U = False
            parsing_V = True
            pdx = 0
            continue
        elif 'SCALARS T' in line:
            break
        #

        if parsing_points and n_parsed_points < N:
            pt = [float(token) for token in line.split(' ')[:2]]
            all_data[pdx, 0] = pt[0]
            all_data[pdx, 1] = pt[1]
            pdx += 1
            n_parsed_points += 1
        #
        elif parsing_U and len(line) > 0:
            all_data[pdx, 2] = float(line)
            pdx += 1
        #
        elif parsing_V and len(line) > 0:
            all_data[pdx, 3] = float(line)
            pdx += 1
        #
    #

    np.save(vtk_filename[:-4], all_data)
    vtk_file.close()

    t = float(vtk_filename.split('-')[1][:-4])
    fields_metadata.append({'filename' : base_filename[:-4]+'.npy', 't' : t, 'tdx' : tdx})
    tdx += 1
    if tdx == len(vtk_filenames):
        print('ave vector norm',np.linalg.norm(all_data[:,2:], axis = 1).mean())
#

fields_metadata_filename = os.path.join(sim_dir, 'fields_metadata.json')
json.dump(fields_metadata, open(fields_metadata_filename, 'w'))
