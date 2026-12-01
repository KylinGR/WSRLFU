"""Run three controllers on the illustrated delivery and two sealed two-source controllers."""
from pathlib import Path
import subprocess
import sys


def same_delivery():
    import live

    live.boot()
    try:
        chosen = next(world for world in live.worlds()
                      if tuple(world[:3]) == (0, 1, 1)
                      and tuple(world[3]) == tuple(world[4]) == (1, 1))
        for method in ('joint', 'legacy', 'one_total'):
            live.execute((chosen, method))
    finally:
        live.robot.render.close()


def sealed_policies():
    import online

    online.boot()
    try:
        jobs = online.registry()
        for job in jobs[:2]:
            online.execute(job)
    finally:
        online.robot.render.close()


if __name__ == '__main__':
    script = Path(__file__).resolve()
    if sys.argv[1:] == ['sealed']:
        sys.path.insert(0, str(script.parent.parent / 'implementable_regret'))
        sealed_policies()
    else:
        same_delivery()
        subprocess.run([sys.executable, str(script), 'sealed'], check=True)
