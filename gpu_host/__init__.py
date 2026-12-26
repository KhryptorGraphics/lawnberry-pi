"""The GPU machine of a property: a Thor or the V100 server (``docs/gpu-machines.md``).

Standard library only: it answers before any environment is installed. Run from the repository root:

    python3 -m gpu_host                      what this machine is, who has the card, what runs here
    python3 -m gpu_host install training     the programs of a set, in a folder of their own
    python3 -m gpu_host run PART -- COMMAND  the command, once the card has room for that part
    python3 -m gpu_host track                "thor" or "v100", for scripts
    python3 -m gpu_host env training         the folder of that environment, for scripts
    python3 -m gpu_host data                 the folder of datasets and models, for scripts
"""
