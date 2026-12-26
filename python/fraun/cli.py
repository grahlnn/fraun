import argparse

from .builder import append, build
from .encoder import MODEL, Encoder
from .projection import export_uce
from .serve_embed import serve


def main():
    parser = argparse.ArgumentParser(prog="fraun")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-uce")
    export.add_argument("folder")
    export.add_argument("--source")
    export.add_argument("--semantic-range", type=int, nargs=2)
    export.add_argument("--blocked-concept-ids", type=int, nargs="+", default=[])
    export.add_argument("--int8", action="store_true")
    for name in ("build", "append", "embed-server"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--model", default=MODEL)
        if name == "embed-server":
            cmd.add_argument("--device")
            cmd.add_argument("--port", type=int, default=0)
        else:
            cmd.add_argument("folder")
            cmd.add_argument("documents", nargs="?" if name == "append" else None)
            cmd.add_argument("--devices", nargs="+", default=[None])
            cmd.add_argument("--batch-size", type=int, default=8)
            if name == "append":
                cmd.add_argument("--delete", action="append", default=[])
    args = vars(parser.parse_args())
    name = args.pop("command")
    if name == "export-uce":
        print(export_uce(**args))
    elif name == "embed-server":
        serve(**args)
    else:
        model = args.pop("model")
        devices = args.pop("devices")
        if args["documents"]:
            args["encoders"] = [Encoder(d, model) for d in devices]
        elif not args.get("delete"):
            parser.error("supply documents or --delete")
        if name == "build":
            print(build(**args))
        else:
            append(**args)


if __name__ == "__main__":
    main()
