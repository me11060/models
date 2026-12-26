{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";

      pkgs = import nixpkgs { inherit system; };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          python311
        ];

        env.LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
          pkgs.stdenv.cc.cc.lib
        ];

        shellHook = ''
          if [ ! -d .venv ]; then
            python -m venv .venv
          fi

          source .venv/bin/activate

          pip install --upgrade pip
          pip install tensorflow==2.21.0 tf-keras==2.21.0 tensorflow-text==2.21.1
          pip install -r official/requirements.txt
        '';
      };
    };
}
