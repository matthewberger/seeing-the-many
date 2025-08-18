# seeing-the-many

This project contains the source code for our paper "Seeing the Many: Exploring Parameter Distributions Conditioned on Features in Surrogates".

The code allows one to:
1. Run a set of simulations covering a predefined parameter space for use in surrogate modeling.
2. Build surrogate models.
3. Evaluate the surrogates.
4. Serve the surrogate models to a web-based client for visual exploration.

## Running simulations

We have provided scripts for running [WaterLily](https://github.com/WaterLily-jl/WaterLily.jl) simulations, namely for a circle obstacle that varies in position, and [gerris](http://gerris.dalembert.upmc.fr/) simulations, namely for NACA airfoil and Rayleigh-Taylor instability simulations.

### circle

To run simulations for the circle obstacle, go to directory `data/WaterLily/circle`, and run the following:

```
./run.sh
```

This will run the WaterLily simulator for a randomly-sampled position of the circle obstacle, for 1,000 different parameter configurations. Each simulation will be stored in a directory titled `sim_id`, with `id` being an integer to uniquely identify the parameter configuration.

The resulting time-varying vector field for each simulation will be stored as a sequence of NumPy arrays for individual time steps, while `metadata.json` will contain the parameter information.

Note: depending on the versions of julia and WaterLily, it is possible that some simulations might fail to run. There is a `check.py` script to identify those failed simulations, for which one can rerun the simulation again using `run.sh`.

### NACA airfoil

To run simulations for NACA airfoils of varying shape, go to directory `data/gerris/assym_airfoil`.

To set up the directories containing paramter-specific information, first run the following:

```
python setup_sims.py all_data.json
```

This will create 1,000 directories with names `sim_id`, in analogy to the above.

Once the directories have been created, simply run:

```
./run_sims.sh
```

This will run gerris for each parameter configuration. The resulting time-varying vector field and parameters will be stored in a similar manner.

### Rayleigh-Taylor instability

This follows a similar format. First, go to directory `data/gerris/rt` and run:

```
python populate_sims.py
```

This will create 1,700 directories, each directory corresponding to a parameter configuration.

Next, run:

```
./run_sims.sh
```

The data format is identical to what is produced in the NACA airfoil simulations.

## Building surrogates

## Evaluating surrogates

## Serving surrogates for visual exploration