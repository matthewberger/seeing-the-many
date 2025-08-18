using Printf
using WaterLily
using JSON3
using NPZ

function circle(n,m,cx,cy,ν;U=1)
    center = [cx, cy]
    r_ab = [m/8, m/8]
    body = AutoBody((x,t)->√sum(abs2, (x .- center) ./ r_ab) - 1)
    Simulation((n,m), (U,0), m/8; ν=ν, body)
end

sim_dir = "sim_$(lpad(ARGS[1], 6, "0"))"
mkdir(sim_dir)
println(sim_dir)

# Initialize and run
x_res = 3*2^7
y_res = 2^8

min_y = y_res/4
max_y = (3*y_res)/4
min_x = y_res/4
max_x = y_res/2
cx = min_x + rand()*(max_x-min_x)
cy = min_y + rand()*(max_y-min_y)

ν = ((y_res/8)/250)

sim = circle(x_res,y_res,cx,cy,ν)

subsample_freq = 50
n_subsample = trunc(Int32, (x_res*y_res) / subsample_freq)

t₀ = round(sim_time(sim))
duration=50
frac = 10
step=1/frac
global t_ind = 1

for tᵢ in range(t₀,t₀+duration;step)
    remeasure=false
    sim_step!(sim,tᵢ;remeasure)
    rand_x = rand(Int, n_subsample) .|> abs .|> d -> d%x_res .+ 1
    rand_y = rand(Int, n_subsample) .|> abs .|> d -> d%y_res .+ 1
    ut = sim.flow.u[CartesianIndex.(rand_x, rand_y), :]
    #println(size(ut))

    x_coords = convert(Array{Float32}, rand_x)
    y_coords = convert(Array{Float32}, rand_y)
    t_coords = sum(@view(sim.flow.Δt[1:end-1])) .* ones(Float32, n_subsample)

    frame_data = zeros(Float32, n_subsample, 5)
    frame_data[:, 1] = x_coords
    frame_data[:, 2] = y_coords
    frame_data[:, 3] = t_coords
    frame_data[:, 4] = ut[:, 1]
    frame_data[:, 5] = ut[:, 2]
    frame_filename = "vecs_$(lpad(t_ind, 6, "0")).npy"
    npzwrite("$(sim_dir)/$(frame_filename)", frame_data)

    #println("tU/L=",round(tᵢ,digits=4),", Δt=",round(sim.flow.Δt[end],digits=3),", time ", round(sum(@view(sim.flow.Δt[1:end-1])),digits=4), "U", size(sim.flow.u))
    #println(all_data[t_ind,1:5,:])

    global t_ind=t_ind+1
end

metadata = Dict("cx"=>cx, "cy"=>cy, "viscosity"=>ν, "r"=>y_res/8, "res_x"=>x_res, "res_y"=>y_res, "T"=>1600, "res_t"=>(t_ind-1))
open("$(sim_dir)/metadata.json", "w") do io
    JSON3.write(io, metadata)
end
