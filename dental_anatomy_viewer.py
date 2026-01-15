#!/usr/bin/env python3
"""
Dental Anatomy 3D Viewer
Application GUI pour visualiser l'anatomie dentaire en 3D
- Support STL (crane, mandibule, dents)
- Teleradiographies sur plans 3D
- Controles de transparence et visibilite
- Glisser-deposer de fichiers et repertoires
"""

import sys
import os
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QSlider, QLabel, QCheckBox, QPushButton, QFileDialog,
    QScrollArea, QSplitter, QFrame, QDoubleSpinBox, QTabWidget,
    QGridLayout, QColorDialog, QComboBox, QMessageBox
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QPalette

import vtk
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor


class STLObject:
    """Classe pour gerer un objet STL dans la scene"""

    def __init__(self, filepath: str, renderer: vtk.vtkRenderer, name: str = None):
        self.filepath = filepath
        self.name = name or Path(filepath).stem
        self.renderer = renderer
        self.visible = True
        self.opacity = 1.0
        self.color = (0.9, 0.9, 0.85)  # Couleur os par defaut

        # Charger le fichier STL
        self.reader = vtk.vtkSTLReader()
        self.reader.SetFileName(filepath)
        self.reader.Update()

        # Mapper
        self.mapper = vtk.vtkPolyDataMapper()
        self.mapper.SetInputConnection(self.reader.GetOutputPort())

        # Acteur
        self.actor = vtk.vtkActor()
        self.actor.SetMapper(self.mapper)
        self.actor.GetProperty().SetColor(*self.color)
        self.actor.GetProperty().SetOpacity(self.opacity)

        # Ajouter a la scene
        self.renderer.AddActor(self.actor)

    def set_opacity(self, opacity: float):
        """Definir l'opacite (0.0 - 1.0)"""
        self.opacity = opacity
        self.actor.GetProperty().SetOpacity(opacity)

    def set_visible(self, visible: bool):
        """Definir la visibilite"""
        self.visible = visible
        self.actor.SetVisibility(visible)

    def set_color(self, r: float, g: float, b: float):
        """Definir la couleur (0.0 - 1.0 pour chaque composante)"""
        self.color = (r, g, b)
        self.actor.GetProperty().SetColor(r, g, b)

    def remove(self):
        """Retirer l'objet de la scene"""
        self.renderer.RemoveActor(self.actor)


class ImagePlane:
    """Classe pour gerer une image (teleradiographie) sur un plan 3D avec gizmo"""

    def __init__(self, filepath: str, renderer: vtk.vtkRenderer, interactor=None, name: str = None):
        self.filepath = filepath
        self.name = name or Path(filepath).stem
        self.renderer = renderer
        self.interactor = interactor
        self.visible = True
        self.opacity = 1.0
        self.gizmo_enabled = False
        self.on_transform_changed = None  # Callback pour notifier les changements

        # Position et rotation
        self.position = [0.0, 0.0, 0.0]
        self.rotation = [0.0, 0.0, 0.0]  # Rotation autour de X, Y, Z
        self.scale = 1.0

        # Charger l'image
        ext = Path(filepath).suffix.lower()
        if ext in ['.jpg', '.jpeg']:
            self.reader = vtk.vtkJPEGReader()
        elif ext == '.png':
            self.reader = vtk.vtkPNGReader()
        elif ext in ['.tif', '.tiff']:
            self.reader = vtk.vtkTIFFReader()
        elif ext == '.bmp':
            self.reader = vtk.vtkBMPReader()
        else:
            raise ValueError(f"Format d'image non supporte: {ext}")

        self.reader.SetFileName(filepath)
        self.reader.Update()

        # Obtenir les dimensions de l'image
        dims = self.reader.GetOutput().GetDimensions()
        self.width = dims[0]
        self.height = dims[1]

        # Creer la texture
        self.texture = vtk.vtkTexture()
        self.texture.SetInputConnection(self.reader.GetOutputPort())
        self.texture.InterpolateOn()

        # Creer le plan - utiliser les dimensions de l'image
        self.aspect = self.height / self.width if self.width > 0 else 1.0
        self.plane_size = 100  # Taille de base du plan

        self.plane_source = vtk.vtkPlaneSource()
        self.plane_source.SetOrigin(-self.plane_size, -self.plane_size * self.aspect, 0)
        self.plane_source.SetPoint1(self.plane_size, -self.plane_size * self.aspect, 0)
        self.plane_source.SetPoint2(-self.plane_size, self.plane_size * self.aspect, 0)
        self.plane_source.Update()

        # Mapper pour la face avant
        self.mapper_front = vtk.vtkPolyDataMapper()
        self.mapper_front.SetInputConnection(self.plane_source.GetOutputPort())

        # Acteur face avant
        self.actor_front = vtk.vtkActor()
        self.actor_front.SetMapper(self.mapper_front)
        self.actor_front.SetTexture(self.texture)
        self.actor_front.GetProperty().SetOpacity(self.opacity)

        # Creer un plan inverse pour la face arriere
        self.reverse_filter = vtk.vtkReverseSense()
        self.reverse_filter.SetInputConnection(self.plane_source.GetOutputPort())
        self.reverse_filter.ReverseCellsOn()
        self.reverse_filter.ReverseNormalsOn()
        self.reverse_filter.Update()

        # Mapper pour la face arriere
        self.mapper_back = vtk.vtkPolyDataMapper()
        self.mapper_back.SetInputConnection(self.reverse_filter.GetOutputPort())

        # Acteur face arriere (image miroir)
        self.actor_back = vtk.vtkActor()
        self.actor_back.SetMapper(self.mapper_back)
        self.actor_back.SetTexture(self.texture)
        self.actor_back.GetProperty().SetOpacity(self.opacity)

        # Creer l'assembly pour grouper les deux faces
        self.assembly = vtk.vtkAssembly()
        self.assembly.AddPart(self.actor_front)
        self.assembly.AddPart(self.actor_back)

        # Ajouter l'assembly a la scene
        self.renderer.AddActor(self.assembly)

        # Creer le gizmo (BoxWidget2)
        self.box_widget = None
        if self.interactor:
            self._setup_gizmo()

    def _setup_gizmo(self):
        """Configure le widget de manipulation (gizmo)"""
        self.box_widget = vtk.vtkBoxWidget2()
        self.box_widget.SetInteractor(self.interactor)

        # Configurer la representation du box widget
        self.box_rep = vtk.vtkBoxRepresentation()
        self.box_rep.SetPlaceFactor(1.0)

        # Placer le widget autour de l'assembly
        bounds = self.assembly.GetBounds()
        self.box_rep.PlaceWidget(bounds)

        self.box_widget.SetRepresentation(self.box_rep)

        # Callback pour la manipulation
        self.box_widget.AddObserver('InteractionEvent', self._on_gizmo_interaction)
        self.box_widget.AddObserver('EndInteractionEvent', self._on_gizmo_end)

    def _on_gizmo_interaction(self, obj, event):
        """Callback appele pendant la manipulation du gizmo"""
        if self.box_widget and self.box_rep:
            # Obtenir la transformation du widget
            transform = vtk.vtkTransform()
            self.box_rep.GetTransform(transform)

            # Appliquer la transformation a l'assembly
            self.assembly.SetUserTransform(transform)

    def _on_gizmo_end(self, obj, event):
        """Callback appele a la fin de la manipulation"""
        if self.box_widget and self.box_rep:
            # Extraire la position et rotation de la transformation
            transform = vtk.vtkTransform()
            self.box_rep.GetTransform(transform)

            # Obtenir la position
            pos = transform.GetPosition()
            self.position = list(pos)

            # Obtenir l'orientation (en degres)
            orientation = transform.GetOrientation()
            self.rotation = list(orientation)

            # Obtenir l'echelle
            scale = transform.GetScale()
            self.scale = scale[0]  # Utiliser l'echelle X comme reference

            # Notifier le callback si defini
            if self.on_transform_changed:
                self.on_transform_changed()

    def set_gizmo_enabled(self, enabled: bool):
        """Activer/desactiver le gizmo"""
        self.gizmo_enabled = enabled
        if self.box_widget:
            if enabled:
                # Mettre a jour la position du widget
                self._update_gizmo_position()
                self.box_widget.On()
            else:
                self.box_widget.Off()

    def _update_gizmo_position(self):
        """Met a jour la position du gizmo pour correspondre a l'assembly"""
        if self.box_widget and self.box_rep:
            # Creer la transformation actuelle
            transform = vtk.vtkTransform()
            transform.Translate(*self.position)
            transform.RotateX(self.rotation[0])
            transform.RotateY(self.rotation[1])
            transform.RotateZ(self.rotation[2])
            transform.Scale(self.scale, self.scale, self.scale)

            # Appliquer au widget
            self.box_rep.SetTransform(transform)

    def _update_transform(self):
        """Met a jour la transformation de l'assembly"""
        transform = vtk.vtkTransform()
        transform.Translate(*self.position)
        transform.RotateX(self.rotation[0])
        transform.RotateY(self.rotation[1])
        transform.RotateZ(self.rotation[2])
        transform.Scale(self.scale, self.scale, self.scale)

        self.assembly.SetUserTransform(transform)

        # Mettre a jour le gizmo si actif
        if self.gizmo_enabled and self.box_widget:
            self._update_gizmo_position()

    def set_position(self, x: float, y: float, z: float):
        """Definir la position"""
        self.position = [x, y, z]
        self._update_transform()

    def set_rotation(self, rx: float, ry: float, rz: float):
        """Definir la rotation (en degres)"""
        self.rotation = [rx, ry, rz]
        self._update_transform()

    def set_scale(self, scale: float):
        """Definir l'echelle"""
        self.scale = scale
        self._update_transform()

    def set_opacity(self, opacity: float):
        """Definir l'opacite"""
        self.opacity = opacity
        self.actor_front.GetProperty().SetOpacity(opacity)
        self.actor_back.GetProperty().SetOpacity(opacity)

    def set_visible(self, visible: bool):
        """Definir la visibilite"""
        self.visible = visible
        self.assembly.SetVisibility(visible)
        # Desactiver le gizmo si l'objet est masque
        if not visible and self.gizmo_enabled:
            self.set_gizmo_enabled(False)

    def remove(self):
        """Retirer les acteurs de la scene"""
        if self.box_widget:
            self.box_widget.Off()
        self.renderer.RemoveActor(self.assembly)


class STLControlWidget(QGroupBox):
    """Widget de controle pour un objet STL"""

    def __init__(self, stl_object: STLObject, parent=None, on_remove=None):
        super().__init__(stl_object.name, parent)
        self.stl_object = stl_object
        self.on_remove = on_remove
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # Visibilite
        self.visible_cb = QCheckBox("Visible")
        self.visible_cb.setChecked(True)
        self.visible_cb.stateChanged.connect(self._on_visibility_changed)
        layout.addWidget(self.visible_cb)

        # Transparence
        opacity_layout = QHBoxLayout()
        opacity_layout.addWidget(QLabel("Opacite:"))
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        opacity_layout.addWidget(self.opacity_slider)
        self.opacity_label = QLabel("100%")
        opacity_layout.addWidget(self.opacity_label)
        layout.addLayout(opacity_layout)

        # Couleur
        color_layout = QHBoxLayout()
        self.color_btn = QPushButton("Couleur")
        self.color_btn.clicked.connect(self._on_color_clicked)
        self._update_color_button()
        color_layout.addWidget(self.color_btn)
        color_layout.addStretch()
        layout.addLayout(color_layout)

        # Bouton supprimer
        self.remove_btn = QPushButton("Supprimer")
        self.remove_btn.clicked.connect(self._on_remove_clicked)
        layout.addWidget(self.remove_btn)

    def _update_color_button(self):
        r, g, b = self.stl_object.color
        color = QColor(int(r * 255), int(g * 255), int(b * 255))
        self.color_btn.setStyleSheet(f"background-color: {color.name()};")

    def _on_visibility_changed(self, state):
        self.stl_object.set_visible(state == Qt.CheckState.Checked)
        self.window().render()

    def _on_opacity_changed(self, value):
        opacity = value / 100.0
        self.stl_object.set_opacity(opacity)
        self.opacity_label.setText(f"{value}%")
        self.window().render()

    def _on_color_clicked(self):
        r, g, b = self.stl_object.color
        initial = QColor(int(r * 255), int(g * 255), int(b * 255))
        color = QColorDialog.getColor(initial, self, "Choisir une couleur")
        if color.isValid():
            self.stl_object.set_color(
                color.red() / 255.0,
                color.green() / 255.0,
                color.blue() / 255.0
            )
            self._update_color_button()
            self.window().render()

    def _on_remove_clicked(self):
        if self.on_remove:
            self.on_remove(self)


class ImageControlWidget(QGroupBox):
    """Widget de controle pour une image/teleradiographie"""

    def __init__(self, image_plane: ImagePlane, parent=None, on_remove=None):
        super().__init__(image_plane.name, parent)
        self.image_plane = image_plane
        self.on_remove = on_remove
        self._setup_ui()

        # Configurer le callback pour la synchronisation du gizmo
        self.image_plane.on_transform_changed = self._sync_from_gizmo

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # Visibilite et Gizmo sur la meme ligne
        vis_gizmo_layout = QHBoxLayout()

        self.visible_cb = QCheckBox("Visible")
        self.visible_cb.setChecked(True)
        self.visible_cb.stateChanged.connect(self._on_visibility_changed)
        vis_gizmo_layout.addWidget(self.visible_cb)

        self.gizmo_btn = QPushButton("Gizmo")
        self.gizmo_btn.setCheckable(True)
        self.gizmo_btn.setChecked(False)
        self.gizmo_btn.setStyleSheet("QPushButton:checked { background-color: #2a82da; }")
        self.gizmo_btn.clicked.connect(self._on_gizmo_toggled)
        vis_gizmo_layout.addWidget(self.gizmo_btn)

        layout.addLayout(vis_gizmo_layout)

        # Transparence
        opacity_layout = QHBoxLayout()
        opacity_layout.addWidget(QLabel("Opacite:"))
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        opacity_layout.addWidget(self.opacity_slider)
        self.opacity_label = QLabel("100%")
        opacity_layout.addWidget(self.opacity_label)
        layout.addLayout(opacity_layout)

        # Echelle
        scale_layout = QHBoxLayout()
        scale_layout.addWidget(QLabel("Echelle:"))
        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.01, 10.0)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(1.0)
        self.scale_spin.valueChanged.connect(self._on_scale_changed)
        scale_layout.addWidget(self.scale_spin)
        layout.addLayout(scale_layout)

        # Position
        pos_group = QGroupBox("Position")
        pos_layout = QGridLayout(pos_group)

        pos_layout.addWidget(QLabel("X:"), 0, 0)
        self.pos_x_spin = QDoubleSpinBox()
        self.pos_x_spin.setRange(-1000, 1000)
        self.pos_x_spin.setSingleStep(1)
        self.pos_x_spin.valueChanged.connect(self._on_position_changed)
        pos_layout.addWidget(self.pos_x_spin, 0, 1)

        pos_layout.addWidget(QLabel("Y:"), 1, 0)
        self.pos_y_spin = QDoubleSpinBox()
        self.pos_y_spin.setRange(-1000, 1000)
        self.pos_y_spin.setSingleStep(1)
        self.pos_y_spin.valueChanged.connect(self._on_position_changed)
        pos_layout.addWidget(self.pos_y_spin, 1, 1)

        pos_layout.addWidget(QLabel("Z:"), 2, 0)
        self.pos_z_spin = QDoubleSpinBox()
        self.pos_z_spin.setRange(-1000, 1000)
        self.pos_z_spin.setSingleStep(1)
        self.pos_z_spin.valueChanged.connect(self._on_position_changed)
        pos_layout.addWidget(self.pos_z_spin, 2, 1)

        layout.addWidget(pos_group)

        # Rotation
        rot_group = QGroupBox("Rotation (degres)")
        rot_layout = QGridLayout(rot_group)

        rot_layout.addWidget(QLabel("Rx:"), 0, 0)
        self.rot_x_spin = QDoubleSpinBox()
        self.rot_x_spin.setRange(-180, 180)
        self.rot_x_spin.setSingleStep(1)
        self.rot_x_spin.valueChanged.connect(self._on_rotation_changed)
        rot_layout.addWidget(self.rot_x_spin, 0, 1)

        rot_layout.addWidget(QLabel("Ry:"), 1, 0)
        self.rot_y_spin = QDoubleSpinBox()
        self.rot_y_spin.setRange(-180, 180)
        self.rot_y_spin.setSingleStep(1)
        self.rot_y_spin.valueChanged.connect(self._on_rotation_changed)
        rot_layout.addWidget(self.rot_y_spin, 1, 1)

        rot_layout.addWidget(QLabel("Rz:"), 2, 0)
        self.rot_z_spin = QDoubleSpinBox()
        self.rot_z_spin.setRange(-180, 180)
        self.rot_z_spin.setSingleStep(1)
        self.rot_z_spin.valueChanged.connect(self._on_rotation_changed)
        rot_layout.addWidget(self.rot_z_spin, 2, 1)

        layout.addWidget(rot_group)

        # Presets de position
        preset_layout = QHBoxLayout()
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["Preset...", "Profil (lateral)", "Face (frontal)", "Axial"])
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        preset_layout.addWidget(self.preset_combo)
        layout.addLayout(preset_layout)

        # Bouton supprimer
        self.remove_btn = QPushButton("Supprimer")
        self.remove_btn.clicked.connect(self._on_remove_clicked)
        layout.addWidget(self.remove_btn)

    def _on_visibility_changed(self, state):
        self.image_plane.set_visible(state == Qt.CheckState.Checked)
        self.window().render()

    def _on_opacity_changed(self, value):
        opacity = value / 100.0
        self.image_plane.set_opacity(opacity)
        self.opacity_label.setText(f"{value}%")
        self.window().render()

    def _on_scale_changed(self, value):
        self.image_plane.set_scale(value)
        self.window().render()

    def _on_position_changed(self):
        self.image_plane.set_position(
            self.pos_x_spin.value(),
            self.pos_y_spin.value(),
            self.pos_z_spin.value()
        )
        self.window().render()

    def _on_rotation_changed(self):
        self.image_plane.set_rotation(
            self.rot_x_spin.value(),
            self.rot_y_spin.value(),
            self.rot_z_spin.value()
        )
        self.window().render()

    def _on_preset_selected(self, index):
        if index == 0:
            return

        # Bloquer les signaux pendant la mise a jour
        self.rot_x_spin.blockSignals(True)
        self.rot_y_spin.blockSignals(True)
        self.rot_z_spin.blockSignals(True)

        if index == 1:  # Profil (lateral)
            self.rot_x_spin.setValue(0)
            self.rot_y_spin.setValue(90)
            self.rot_z_spin.setValue(0)
        elif index == 2:  # Face (frontal)
            self.rot_x_spin.setValue(0)
            self.rot_y_spin.setValue(0)
            self.rot_z_spin.setValue(0)
        elif index == 3:  # Axial
            self.rot_x_spin.setValue(90)
            self.rot_y_spin.setValue(0)
            self.rot_z_spin.setValue(0)

        self.rot_x_spin.blockSignals(False)
        self.rot_y_spin.blockSignals(False)
        self.rot_z_spin.blockSignals(False)

        self._on_rotation_changed()
        self.preset_combo.setCurrentIndex(0)

    def _on_gizmo_toggled(self, checked):
        """Activer/desactiver le gizmo"""
        self.image_plane.set_gizmo_enabled(checked)
        self.window().render()

    def _sync_from_gizmo(self):
        """Synchroniser les spinboxes avec les valeurs du gizmo"""
        # Bloquer les signaux pour eviter les boucles
        self.pos_x_spin.blockSignals(True)
        self.pos_y_spin.blockSignals(True)
        self.pos_z_spin.blockSignals(True)
        self.rot_x_spin.blockSignals(True)
        self.rot_y_spin.blockSignals(True)
        self.rot_z_spin.blockSignals(True)
        self.scale_spin.blockSignals(True)

        # Mettre a jour les valeurs
        self.pos_x_spin.setValue(self.image_plane.position[0])
        self.pos_y_spin.setValue(self.image_plane.position[1])
        self.pos_z_spin.setValue(self.image_plane.position[2])
        self.rot_x_spin.setValue(self.image_plane.rotation[0])
        self.rot_y_spin.setValue(self.image_plane.rotation[1])
        self.rot_z_spin.setValue(self.image_plane.rotation[2])
        self.scale_spin.setValue(self.image_plane.scale)

        # Debloquer les signaux
        self.pos_x_spin.blockSignals(False)
        self.pos_y_spin.blockSignals(False)
        self.pos_z_spin.blockSignals(False)
        self.rot_x_spin.blockSignals(False)
        self.rot_y_spin.blockSignals(False)
        self.rot_z_spin.blockSignals(False)
        self.scale_spin.blockSignals(False)

        self.window().render()

    def _on_remove_clicked(self):
        if self.on_remove:
            self.on_remove(self)


class DentalAnatomyViewer(QMainWindow):
    """Fenetre principale de l'application"""

    def __init__(self):
        super().__init__()
        self.stl_objects = []
        self.image_planes = []
        self._setup_ui()
        self._setup_vtk()
        self.setAcceptDrops(True)

    def _setup_ui(self):
        self.setWindowTitle("Visualiseur Anatomie Dentaire 3D")
        self.setMinimumSize(1200, 800)

        # Widget central avec splitter
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # Zone de visualisation VTK
        self.vtk_widget = QVTKRenderWindowInteractor(central_widget)
        splitter.addWidget(self.vtk_widget)

        # Panneau de controle (scrollable)
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)

        # Boutons d'importation
        import_group = QGroupBox("Importation")
        import_layout = QVBoxLayout(import_group)

        self.import_stl_btn = QPushButton("Importer STL...")
        self.import_stl_btn.clicked.connect(self._import_stl)
        import_layout.addWidget(self.import_stl_btn)

        self.import_dir_btn = QPushButton("Importer Repertoire STL...")
        self.import_dir_btn.clicked.connect(self._import_directory)
        import_layout.addWidget(self.import_dir_btn)

        self.import_image_btn = QPushButton("Importer Image...")
        self.import_image_btn.clicked.connect(self._import_image)
        import_layout.addWidget(self.import_image_btn)

        drop_label = QLabel("Ou glisser-deposer des fichiers/repertoires")
        drop_label.setStyleSheet("color: gray; font-style: italic;")
        drop_label.setWordWrap(True)
        import_layout.addWidget(drop_label)

        control_layout.addWidget(import_group)

        # Onglets pour les controles
        self.tabs = QTabWidget()

        # Onglet STL
        self.stl_scroll = QScrollArea()
        self.stl_scroll.setWidgetResizable(True)
        self.stl_container = QWidget()
        self.stl_layout = QVBoxLayout(self.stl_container)
        self.stl_layout.addStretch()
        self.stl_scroll.setWidget(self.stl_container)
        self.tabs.addTab(self.stl_scroll, "Modeles 3D")

        # Onglet Images
        self.image_scroll = QScrollArea()
        self.image_scroll.setWidgetResizable(True)
        self.image_container = QWidget()
        self.image_layout = QVBoxLayout(self.image_container)
        self.image_layout.addStretch()
        self.image_scroll.setWidget(self.image_container)
        self.tabs.addTab(self.image_scroll, "Teleradiographies")

        control_layout.addWidget(self.tabs)

        # Controles globaux
        global_group = QGroupBox("Controles Globaux")
        global_layout = QVBoxLayout(global_group)

        # Reset camera
        self.reset_camera_btn = QPushButton("Reset Camera")
        self.reset_camera_btn.clicked.connect(self._reset_camera)
        global_layout.addWidget(self.reset_camera_btn)

        # Fond
        bg_layout = QHBoxLayout()
        bg_layout.addWidget(QLabel("Fond:"))
        self.bg_combo = QComboBox()
        self.bg_combo.addItems(["Noir", "Blanc", "Gris", "Gradient"])
        self.bg_combo.currentIndexChanged.connect(self._on_bg_changed)
        bg_layout.addWidget(self.bg_combo)
        global_layout.addLayout(bg_layout)

        # Tout afficher/masquer
        show_all_layout = QHBoxLayout()
        self.show_all_stl_btn = QPushButton("Afficher tous STL")
        self.show_all_stl_btn.clicked.connect(lambda: self._set_all_visibility(True, 'stl'))
        show_all_layout.addWidget(self.show_all_stl_btn)
        self.hide_all_stl_btn = QPushButton("Masquer tous STL")
        self.hide_all_stl_btn.clicked.connect(lambda: self._set_all_visibility(False, 'stl'))
        show_all_layout.addWidget(self.hide_all_stl_btn)
        global_layout.addLayout(show_all_layout)

        control_layout.addWidget(global_group)
        control_layout.addStretch()

        # Scroll area pour le panneau de controle
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(control_panel)
        scroll.setMinimumWidth(320)
        scroll.setMaximumWidth(400)
        splitter.addWidget(scroll)

        # Proportions du splitter
        splitter.setSizes([800, 350])

    def _setup_vtk(self):
        """Configuration du rendu VTK"""
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.1, 0.1, 0.1)

        self.vtk_widget.GetRenderWindow().AddRenderer(self.renderer)

        # Interacteur
        self.interactor = self.vtk_widget.GetRenderWindow().GetInteractor()
        style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(style)

        # Axes
        self.axes = vtk.vtkAxesActor()
        self.axes_widget = vtk.vtkOrientationMarkerWidget()
        self.axes_widget.SetOrientationMarker(self.axes)
        self.axes_widget.SetInteractor(self.interactor)
        self.axes_widget.SetViewport(0.0, 0.0, 0.15, 0.15)
        self.axes_widget.EnabledOn()
        self.axes_widget.InteractiveOff()

        # Demarrer l'interacteur
        self.interactor.Initialize()

    def render(self):
        """Mettre a jour le rendu"""
        self.vtk_widget.GetRenderWindow().Render()

    def _reset_camera(self):
        """Reinitialiser la camera"""
        self.renderer.ResetCamera()
        self.render()

    def _on_bg_changed(self, index):
        """Changer la couleur de fond"""
        if index == 0:  # Noir
            self.renderer.SetBackground(0.1, 0.1, 0.1)
            self.renderer.SetBackground2(0.1, 0.1, 0.1)
            self.renderer.GradientBackgroundOff()
        elif index == 1:  # Blanc
            self.renderer.SetBackground(1.0, 1.0, 1.0)
            self.renderer.SetBackground2(1.0, 1.0, 1.0)
            self.renderer.GradientBackgroundOff()
        elif index == 2:  # Gris
            self.renderer.SetBackground(0.5, 0.5, 0.5)
            self.renderer.SetBackground2(0.5, 0.5, 0.5)
            self.renderer.GradientBackgroundOff()
        elif index == 3:  # Gradient
            self.renderer.SetBackground(0.1, 0.1, 0.2)
            self.renderer.SetBackground2(0.4, 0.4, 0.5)
            self.renderer.GradientBackgroundOn()
        self.render()

    def _set_all_visibility(self, visible: bool, obj_type: str):
        """Definir la visibilite de tous les objets d'un type"""
        if obj_type == 'stl':
            for obj in self.stl_objects:
                obj.set_visible(visible)
            # Mettre a jour les checkboxes
            for i in range(self.stl_layout.count() - 1):  # -1 pour le stretch
                widget = self.stl_layout.itemAt(i).widget()
                if isinstance(widget, STLControlWidget):
                    widget.visible_cb.setChecked(visible)
        self.render()

    def _import_stl(self):
        """Importer un fichier STL"""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Importer STL", "", "STL Files (*.stl);;All Files (*)"
        )
        if filepath:
            self._add_stl(filepath)

    def _import_directory(self):
        """Importer tous les STL d'un repertoire"""
        directory = QFileDialog.getExistingDirectory(
            self, "Selectionner un repertoire contenant des STL"
        )
        if directory:
            self._add_directory(directory)

    def _import_image(self):
        """Importer une image"""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Importer Image", "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All Files (*)"
        )
        if filepath:
            self._add_image(filepath)

    def _add_stl(self, filepath: str):
        """Ajouter un fichier STL a la scene"""
        try:
            stl_obj = STLObject(filepath, self.renderer)
            self.stl_objects.append(stl_obj)

            # Creer le widget de controle
            control = STLControlWidget(stl_obj, on_remove=self._remove_stl)
            self.stl_layout.insertWidget(self.stl_layout.count() - 1, control)

            # Definir couleur selon le type detecte
            name_lower = stl_obj.name.lower()
            if 'crane' in name_lower or 'skull' in name_lower or 'maxil' in name_lower:
                stl_obj.set_color(0.95, 0.90, 0.80)
            elif 'mandib' in name_lower:
                stl_obj.set_color(0.90, 0.85, 0.75)
            elif 'dent' in name_lower or 'tooth' in name_lower or 'teeth' in name_lower:
                stl_obj.set_color(0.98, 0.98, 0.95)

            control._update_color_button()

            self._reset_camera()
            self.tabs.setCurrentIndex(0)

        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Erreur lors du chargement de {filepath}:\n{e}")

    def _add_directory(self, directory: str):
        """Ajouter tous les STL d'un repertoire"""
        stl_files = list(Path(directory).glob("*.stl")) + list(Path(directory).glob("*.STL"))
        if not stl_files:
            QMessageBox.warning(self, "Attention", "Aucun fichier STL trouve dans ce repertoire.")
            return

        for filepath in sorted(stl_files):
            self._add_stl(str(filepath))

    def _add_image(self, filepath: str):
        """Ajouter une image a la scene"""
        try:
            image_plane = ImagePlane(filepath, self.renderer, self.interactor)
            self.image_planes.append(image_plane)

            # Creer le widget de controle
            control = ImageControlWidget(image_plane, on_remove=self._remove_image)
            self.image_layout.insertWidget(self.image_layout.count() - 1, control)

            self._reset_camera()
            self.tabs.setCurrentIndex(1)

        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Erreur lors du chargement de {filepath}:\n{e}")

    def _remove_stl(self, control: STLControlWidget):
        """Supprimer un objet STL"""
        control.stl_object.remove()
        self.stl_objects.remove(control.stl_object)
        control.setParent(None)
        control.deleteLater()
        self.render()

    def _remove_image(self, control: ImageControlWidget):
        """Supprimer une image"""
        # Desactiver le gizmo avant de supprimer
        control.image_plane.set_gizmo_enabled(False)
        control.image_plane.remove()
        self.image_planes.remove(control.image_plane)
        control.setParent(None)
        control.deleteLater()
        self.render()

    # Gestion du glisser-deposer
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        for url in urls:
            filepath = url.toLocalFile()
            if os.path.isdir(filepath):
                # C'est un repertoire - chercher les STL et images
                self._add_directory(filepath)
                # Chercher aussi les images
                for ext in ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp']:
                    for img_path in Path(filepath).glob(ext):
                        self._add_image(str(img_path))
                    for img_path in Path(filepath).glob(ext.upper()):
                        self._add_image(str(img_path))
            elif os.path.isfile(filepath):
                ext = Path(filepath).suffix.lower()
                if ext == '.stl':
                    self._add_stl(filepath)
                elif ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp']:
                    self._add_image(filepath)

    def closeEvent(self, event):
        """Nettoyage a la fermeture"""
        self.vtk_widget.Finalize()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Style sombre
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(25, 25, 25))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Text, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.ColorRole.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(35, 35, 35))
    app.setPalette(palette)

    window = DentalAnatomyViewer()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
