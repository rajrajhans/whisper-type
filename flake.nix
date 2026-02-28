{
  description = "WhisperType - Voice to text typing for macOS";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        python = pkgs.python3;
        pythonPkgs = python.pkgs;

        pynput = pythonPkgs.pynput.overridePythonAttrs (old: {
          meta = old.meta // { broken = false; };
          dontCheckRuntimeDeps = true;
          dependencies = (old.dependencies or []) ++ [
            pythonPkgs.pyobjc-framework-Quartz
            pythonPkgs.pyobjc-framework-Cocoa
          ];
        });

        pythonEnv = python.withPackages (ps: [
          ps.openai
          pynput
          ps.sounddevice
          ps.numpy
        ]);
      in
      {
        packages.default = pkgs.writeShellScriptBin "whisper-type" ''
          exec ${pythonEnv}/bin/python ${./whisper_type.py} "$@"
        '';

        devShells.default = pkgs.mkShell {
          packages = [
            pythonEnv
            pkgs.portaudio
            pkgs.poetry
          ];

          shellHook = ''
            echo ""
            echo "  WhisperType dev shell"
            echo "  Run: python whisper_type.py"
            echo ""
          '';
        };
      });
}
