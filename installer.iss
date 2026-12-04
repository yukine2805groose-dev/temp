#define MyAppName "Tìm Sách"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "Tìm Sách"

[Setup]
AppId={{5798B1C7-151D-43D8-A608-66CA2FA8C734}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\TimSach
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=installer
OutputBaseFilename=TimSach-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64

[Languages]
Name: "vietnamese"; MessagesFile: "compiler:Languages\Vietnamese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Tạo lối tắt ngoài màn hình Desktop"; GroupDescription: "Lối tắt:"; Flags: checkedonce

[Files]
Source: "dist\TimSach\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\TimSach.exe"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\TimSach.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\TimSach.exe"; Description: "Mở {#MyAppName}"; Flags: nowait postinstall skipifsilent
