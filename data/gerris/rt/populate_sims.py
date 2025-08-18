import os
import json
import random

n_sims = 1700
start_sim = 0

amplitude_range = [0.02, 0.06]
frequency_range = [0.5, 2.0]
phase_range = [-0.25, 0.25]
density_range = [0.8, 1.4]
viscosity_range = [0.002, 0.006]

for s in range(start_sim, n_sims+start_sim):
    amplitude = amplitude_range[0] + random.random() * (amplitude_range[1] - amplitude_range[0])
    frequency = frequency_range[0] + random.random() * (frequency_range[1] - frequency_range[0])
    phase = phase_range[0] + random.random() * (phase_range[1] - phase_range[0])
    density = density_range[0] + random.random() * (density_range[1] - density_range[0])
    viscosity = 0.00313 # viscosity_range[0] + random.random() * (viscosity_range[1] - viscosity_range[0])

    file_in = open("rt_template.gfs", "r")
    simulation_code = file_in.read()
    simulation_code = simulation_code.replace("AMPLITUDE_PH", str(amplitude))
    simulation_code = simulation_code.replace("FREQUENCY_PH", str(frequency))
    simulation_code = simulation_code.replace("PHASE_PH", str(phase))
    simulation_code = simulation_code.replace("DENSITY_PH", str(density))
    simulation_code = simulation_code.replace("VISCOSITY_PH", str(viscosity))
    file_in.close()

    sim_dir = "sim_"+f"{s:06d}"
    os.makedirs(sim_dir, exist_ok = True)
    sim_path = os.path.join(sim_dir, "simulation.gfs")
    file_out = open(sim_path, "w")
    file_out.write(simulation_code)
    file_out.close()

    metadata_path = os.path.join(sim_dir, "metadata.json")
    json.dump({"amplitude" : amplitude, "frequency" : frequency, "phase" : phase, "density" : density, "x_ext" : [-0.5, 0.5], "y_ext" : [-1.5, 2.5]}, open(metadata_path, "w"))
#
