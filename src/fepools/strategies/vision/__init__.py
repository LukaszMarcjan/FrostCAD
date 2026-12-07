__all__ = ["PaDiMCLStrategy", "PatchCoreCLStrategy", "CFACLStrategy", "UCADStrategy"]


def __getattr__(name: str):
    if name == "PaDiMCLStrategy":
        from fepools.strategies.vision.padim_cl import PaDiMCLStrategy

        return PaDiMCLStrategy
    if name == "PatchCoreCLStrategy":
        from fepools.strategies.vision.patchcore_cl import PatchCoreCLStrategy

        return PatchCoreCLStrategy
    if name == "CFACLStrategy":
        from fepools.strategies.vision.cfa_cl import CFACLStrategy

        return CFACLStrategy
    if name == "UCADStrategy":
        from fepools.strategies.vision.ucad import UCADStrategy

        return UCADStrategy
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
