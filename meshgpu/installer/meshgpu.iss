; Inno Setup script — built by .github/workflows/build-windows-app.yml
#ifndef AppVersion
  #define AppVersion "dev"
#endif
[Setup]
AppName=MeshGPU
AppVersion={#AppVersion}
DefaultDirName={localappdata}\MeshGPU
PrivilegesRequired=lowest
OutputBaseFilename=MeshGPU-Setup
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
[Languages]
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
[Files]
Source: "{#Payload}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{userprograms}\MeshGPU"; Filename: "{app}\MeshGPU.exe"
Name: "{userdesktop}\MeshGPU"; Filename: "{app}\MeshGPU.exe"
[Run]
Filename: "{app}\MeshGPU.exe"; Description: "Lancer MeshGPU"; Flags: postinstall nowait
