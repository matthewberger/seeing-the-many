import sys
import os
import shutil
import json

all_data = json.load(open(sys.argv[1], "r"))
all_params = all_data["all_params"]
all_shapes = all_data["all_shapes"]

for pdx, param, shape in zip(range(len(all_params)), all_params, all_shapes):
    sim_dir = "sim_"+format(pdx, "06d")
    os.makedirs(sim_dir, exist_ok = True)

    param_filename = os.path.join(sim_dir, "metadata.json")
    metadata = param
    metadata["x_ext"] = [-.5, 3.5]
    metadata["y_ext"] = [-.5, .5]
    json.dump(metadata, open(param_filename, "w"))

    shape_dat = os.path.join(sim_dir, "shape.dat")
    shape_file = open(shape_dat, "w")
    shape_file.write("naca airfoil\n")
    for coords in reversed(shape[1:]):
        num_0 = "{:.5f}".format(coords[0])
        num_1 = "{:.5f}".format(coords[1])
        if float(num_0) >= 0 and float(num_1) >= 0:
            shape_file.write(" "+num_0+"  "+num_1+"\n")
        elif float(num_0) > 0 and float(num_1) < 0 or float(num_0) < 0 and float(num_1) > 0:
            shape_file.write(" "+num_0+" "+num_1+"\n")
        else:
            shape_file.write(num_0+" "+num_1+"\n")
        #
    #
    shape_file.close()
    shutil.copy("runner.gfs", os.path.join(sim_dir, "runner.gfs"))
#