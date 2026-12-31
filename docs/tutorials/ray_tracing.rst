.. _ray_tracing_tutorials:

Ray tracing
===========

``specula.lib.ray_tracing`` follows the light, ray by ray, through a telescope and its instruments. You
describe the system as in Zemax, or you read a Zemax file, and then you can:

- draw the system and print the list of its surfaces;
- look at the spot diagram and at the wavefront error (OPD) in any point of the field;
- see where the light falls on a surface, for example on a deformable mirror;
- move or tilt a surface and see what changes.

You need no GPU and, but for the last tutorial, no knowledge of SPECULA. These pages are for optical designers, and for whoever wants to
understand the optics in front of an adaptive optics system.

Before you start
----------------

Install SPECULA (see :ref:`installation`, the step on the GPU is not needed) and Jupyter:

.. code-block:: bash

   pip install jupyter

Each tutorial is a notebook: open it, run it, change the numbers. The files are in the folder
``docs/tutorials`` of the SPECULA repository.

The conventions are those of Zemax:

- lengths in millimetres, angles in degrees, wavelengths in micrometres; the OPD is in nanometres;
- the light enters along +z, and the thickness is negative after a mirror;
- a positive field angle moves the image of a telescope toward + in x or y. This is the **opposite** of
  the direction of the star in the rest of SPECULA;
- the entrance pupil is on the first surface.

Tutorials
---------

From the simplest to a real system. Each one says what to expect from theory, compares it with the result, and
ends with something to try.

.. toctree::
   :maxdepth: 1

   A spherical and a parabolic mirror (start here) <ray_tracing_parabola>
   A plano-convex lens: glass, orientation, colour <ray_tracing_singlet>
   A flat mirror at 45 degrees: coordinate breaks <ray_tracing_fold>
   Classical Cassegrain and Ritchey-Chrétien <ray_tracing_cassegrain>
   A relay with two deformable mirrors <ray_tracing_dm_relay>
   The Keck telescope and its adaptive optics relay <ray_tracing_keck_relay>

From the optical design to the AO simulation
--------------------------------------------

For the users of SPECULA: how to use the traced system in a simulation, and how to know if the distortion matters.

.. toctree::
   :maxdepth: 1

   Maps of the relay with two DMs, and error of the correction <ray_tracing_to_ao>

Read a Zemax file
-----------------

``read_zmx`` reads a sequential system from a ``.zmx`` file. Files with extension ``.zos`` or ``.zar`` must first be
saved as ``.zmx`` from Zemax.

.. code-block:: python

   from specula.lib.ray_tracing import read_zmx

   s = read_zmx('my_system.zmx')
   s.table()                                # compare it with the lens data in Zemax
   s.plot_layout()
   s.plot_spot(field=(0, 0.01))

**Always compare the table and the position of a few rays with Zemax**, also out of the axis: a wrong tilt can
give a perfect image on axis. The format of the file is not public, and the reader has been tested only on a few
files.

The reader never changes the system without saying it:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - What it does
     - With what
   * - Reads
     - Standard, Even Asphere, Zernike Standard Sag, Extended Polynomial and Paraxial surfaces, Coordinate Breaks,
       Tilt/Decenter properties of a surface; source at infinity or at a finite distance; primary wavelength.
   * - Gives a warning
     - Apertures and obstructions (no ray is stopped); other configurations than the current one; surfaces before the
       stop that do nothing to the light; keywords that it does not know; Zernike surfaces larger than their
       normalisation radius, if the file does not ask to extrapolate them.
   * - Gives an error
     - Other types of surface; units different from mm; non-sequential systems; afocal systems (add a Paraxial
       lens before the image, and turn off the afocal mode); a stop that is not the first surface acting on the
       light, or that is decentred by its Tilt/Decenter properties; a tilted stop, if the file defines the beam
       by the size of the stop; Zernike terms above radial order 30.

Two pieces of information can be missing in the file, and you can give them:

.. code-block:: python

   s = read_zmx('my_system.zmx', pupil_diameter=100,        # [mm]
                glasses={'N-SF11': 1.7847})                 # refractive index at your wavelength

N-BK7 and fused silica (``F_SILICA``) are already known. A model glass, given in Zemax by its index and its Abbe number, has
no name: here it is called ``MODEL_index_abbe``, and you must give its index too, for example
``glasses={'MODEL_1.489_57.4': 1.489}``. If a glass is missing, the error message says the name to use.

Reference
---------

All the functions are described in the :doc:`Ray Tracing API <../api/ray_tracing>`.
