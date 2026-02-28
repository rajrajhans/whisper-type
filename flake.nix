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
        pythonPkgs = python.pkgs;

        rumps = pythonPkgs.buildPythonPackage rec {
          pname = "rumps";
          version = "0.4.0";
          src = pythonPkgs.fetchPypi {
            inherit pname version;
            hash = "sha256-AmoMKgMG+VijJDILelb/HqWHpP5PaFBMlGgO2UEJXfk=";
          };
          propagatedBuildInputs = [ pythonPkgs.pyobjc-framework-cocoa ];
          doCheck = false;
        };
      in
      {
        devShells.default = pkgs.mkShell {
          packages = [
            (python.withPackages (ps: [
              ps.openai
              ps.pynput
              ps.sounddevice
              ps.numpy
              rumps
            ]))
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
