import os

import numpy as np
from mesh_pyelastica import SceneDynamicMesh, SceneRod
from svt import Scene


def build_muscle_scene(
    rendering_dict_lists,
    direction,
    view_direction,
    rigid_body=None,
    rigid_body_dict=None,
):
    """Build an SVT scene of one or more muscles, and of a rigid body if there is one.

    Parameters
    ----------
    rendering_dict_lists : list
        For each muscle, the list of the rendering dictionaries of its fibers, as
        recorded by MuscleRodCallBack.
    direction, view_direction : numpy.ndarray
        Unit vectors that point up in the image, and from the scene to the camera.
    rigid_body, rigid_body_dict : optional
        A mesh_pyelastica.GeneralRigidBody and the data recorded by its
        DynamicMeshCallBack.
    """
    points = [
        fiber["position"][0] for fibers in rendering_dict_lists for fiber in fibers
    ]
    if rigid_body is not None:
        points.append(rigid_body_dict["vertices"][0])
    points = np.hstack(points)
    lower, upper = points.min(axis=1), points.max(axis=1)
    center = 0.5 * (lower + upper)
    size = np.max(upper - lower)
    eye = center + 2.5 * size * view_direction

    scene = Scene()
    scene.add_camera(
        "side",
        location=eye.tolist(),
        angle=40,
        look_at=center.tolist(),
        sky=direction.tolist(),
    )
    scene.add_light(location=(eye + 2.5 * size * direction).tolist(), color=[1, 1, 1])
    for i, rendering_dict_list in enumerate(rendering_dict_lists):
        for j, rendering_dict in enumerate(rendering_dict_list):
            scene.append(SceneRod("muscle_{0}_fiber_{1}".format(i, j), rendering_dict))
    if rigid_body is not None:
        # PyVista arrays cannot be saved with the scene
        for name in ["vertex_normals", "texture_vertices"]:
            if getattr(rigid_body, name) is not None:
                setattr(rigid_body, name, np.array(getattr(rigid_body, name)))
        mesh = SceneDynamicMesh("rigid_body", rigid_body, rigid_body_dict)
        mesh.color = [0.9, 0.9, 0.9]
        scene.append(mesh)
    return scene


def save_muscle_scene(scene, times, folder, name, interactive, povray):
    """Save a scene to `folder`.

    `interactive` writes a page that plays in a browser. `povray` writes the
    scene to a file that `svt.Scene.load` opens, for rendering with POV-Ray.
    """
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    if interactive:
        scene.render_interactive(path, times)
    if povray:
        scene.export(path)
