{
  description = "WhisperType - Voice to text typing for macOS";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        python = pkgs.python3;
        pythonEnv = python.withPackages (ps: [
          ps.openai
          ps.pynput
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
