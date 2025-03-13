from elastica import *
import numpy as np
import os
import pickle

# Add callback functions for plotting position of the rod later on
class MuscleCallBack(CallBackBaseClass):
    """ """

    def __init__(self, step_skip: int, callback_params: dict):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.callback_params = callback_params

    def make_callback(self, system, time, current_step: int):
        if current_step % self.every == 0:
            self.callback_params["time"].append(time)
            self.callback_params["step"].append(current_step)
            self.callback_params["position"].append(system.position_collection.copy())
            self.callback_params["velocity"].append(system.velocity_collection.copy())
            self.callback_params["acceleration"].append(
                system.acceleration_collection.copy()
            )
            self.callback_params["radius"].append(system.radius.copy())
            self.callback_params["com"].append(system.compute_position_center_of_mass())
            self.callback_params["com_velocity"].append(
                system.compute_velocity_center_of_mass()
            )

            total_energy = (
                system.compute_translational_energy()
                + system.compute_rotational_energy()
                + system.compute_bending_energy()
                + system.compute_shear_energy()
            )
            self.callback_params["total_energy"].append(total_energy)
            self.callback_params["directors"].append(system.director_collection.copy())
            self.callback_params["internal_force"].append(system.internal_forces.copy())
            self.callback_params["external_force"].append(system.external_forces.copy())

            return


class MeshRigidBodyCallBack(CallBackBaseClass):
    """ """

    def __init__(self, step_skip: int, callback_params: dict, **kwargs):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.callback_params = callback_params
        self.kwargs = kwargs

    def make_callback(
        self,
        system,
        time,
        current_step: int,
    ):
        if current_step % self.every == 0:
            self.callback_params["time"].append(time)
            self.callback_params["step"].append(current_step)
            self.callback_params["position"].append(system.position_collection.copy())
            self.callback_params["radius"].append(system.radius)
            self.callback_params["com"].append(system.compute_position_center_of_mass())
            self.callback_params["faces"].append(system.faces.copy())
            self.callback_params["face_centers"].append(system.face_centers.copy())
            self.callback_params["face_normal"].append(system.face_normals.copy())
            self.callback_params["directors"].append(system.director_collection.copy())
            system.update_faces()
            return

def save_muscle_rods_rihno(post_processing_dict_list,filename,save_folder):
    # Save data as npz file
    time = np.array(post_processing_dict_list[0]["time"])
    n_elem = np.array(post_processing_dict_list[0]["position"]).shape[-1]
    n_rods = len(post_processing_dict_list)

    position_history = np.zeros(
        (n_rods, time.shape[0], 3, n_elem + 1)
    )
    radius_history = np.zeros((n_rods, time.shape[0], n_elem))

    for i in range(n_rods):
        position_history[i, :, :, :] = np.array(
            post_processing_dict_list[i]["position"]
        )
        radius_history[i, :, :] = np.array(
            post_processing_dict_list[i]["radius"]
        )

    np.savez(
            os.path.join(save_folder, filename),
            time=time,
            position_history=position_history,
            radius_history=radius_history,
        )
    
def save_muscle_rods_povray(post_processing_dict_list,filename,save_folder):
    # Save data as npz file
    data = {}
    data["time"] = np.array(post_processing_dict_list[0]["time"])
    
    #add probe data
    probe_data = {}
    probe_data["position"] = post_processing_dict["position"]
    probe_data["radius"] = post_processing_dict["radius"]
    probe_data["directors"] = post_processing_dict["directors"]
    data["probe_data"] = probe_data
    
    save_file = os.path.join(save_folder, filename)
    if os.path.exists(save_file):
        os.remove(save_file)
    else:
        os.makedirs(os.path.dirname(save_file), exist_ok=True)
    file = open(save_file, "wb")
    pickle.dump(data, file)
    file.close()